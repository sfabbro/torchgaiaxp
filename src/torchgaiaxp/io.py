"""Fast readers/writers for Gaia DR3 & DR4 XP continuous files (ECSV, Parquet, Archive, FITS, VOTable, ZIP).

The archive's ``XpContinuousMeanSpectrum_*.csv.gz`` files are ECSV: ``#``
header lines, then CSV whose array columns are strings like ``"[1.0, 2.0]"``.
Here each array column is parsed in one vectorised call: the strings are joined
and handed to ``numpy`` once. Also supports:

* :func:`read_archive_parquet` -- ESA Gaia Archive / DataLink Parquet & VOParquet
  with native Arrow list/fixed-size-list columns;
* :func:`from_dataframe` / :func:`to_dataframe` -- GaiaXPy-compatible DataFrames;
* :func:`read_fits` / :func:`write_fits` -- ``torchfits`` primary FITS BINTABLE I/O
  (optional ``astropy`` fallback when ``torchfits`` is absent);
* :func:`read_votable` / :func:`write_votable` -- native XML ``TABLEDATA`` VOTable
  I/O (with ``astropy`` fallback only for binary VOTables);
* :func:`read_avro` -- internal DPAC mean spectrum records;
* :func:`read_zip` / :func:`read_xp` -- compressed archive and ``hdfs://`` auto-dispatch.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import tempfile
import zipfile
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import torch

from ._assets import parse_release, resolve_release
from ._tensor import from_host, resolve_dtype

BANDS = ("bp", "rp")
N_BASES = 55
N_CORR = N_BASES * (N_BASES - 1) // 2
_PARQUET_INPUT_SUFFIXES = (".parquet", ".parquet.gz", ".voparquet", ".voparquet.gz")
_VOTABLE_INPUT_SUFFIXES = (".xml", ".xml.gz", ".vot", ".vot.gz", ".votable", ".votable.gz")
_INPUT_CORRECTED = "torchgaiaxp.input_corrected"
_FITS_CORRECTED = "GXPCORR"
_AVRO_CHUNK_ROWS = 256
_KNOWN_ARRAY_COLUMNS = frozenset({
    "bp_coefficients",
    "rp_coefficients",
    "bp_coefficient_errors",
    "rp_coefficient_errors",
    "bp_coefficient_correlations",
    "rp_coefficient_correlations",
    "bp_coefficient_covariances",
    "rp_coefficient_covariances",
    "bp_covariance_matrix",
    "rp_covariance_matrix",
    "flux",
    "flux_error",
    "correlation",
    "factor",
})


def _is_missing_scalar(val) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(val)
    return type(val).__name__ in ("NAType", "NaTType")


@dataclass
class XPBatch:
    source_id: np.ndarray  # [B] int64
    coefficients: np.ndarray  # [B, 2, N], NaN for a missing band
    errors: np.ndarray | None = None  # [B, 2, N]
    correlations: np.ndarray | None = None  # [B, 2, N*(N-1)//2]
    standard_deviation: np.ndarray | None = None  # [B, 2]
    n_relevant: np.ndarray | None = None  # [B, 2] int
    solution_id: np.ndarray | None = None  # [B] int64
    basis_function_id: np.ndarray | None = None  # [B, 2] int64
    n_parameters: np.ndarray | None = None  # [B, 2] int
    release: str | None = None
    input_corrected: bool = False

    def __len__(self) -> int:
        return int(self.source_id.size)

    def tensors(self, device=None, dtype=None) -> dict[str, torch.Tensor]:
        dtype = resolve_dtype(device, dtype)
        out = {}
        for name, dt in (
            ("source_id", torch.int64),
            ("coefficients", dtype),
            ("errors", dtype),
            ("correlations", dtype),
            ("standard_deviation", dtype),
            ("n_relevant", torch.int64),
            ("solution_id", torch.int64),
            ("basis_function_id", torch.int64),
            ("n_parameters", torch.int64),
        ):
            val = getattr(self, name)
            if val is not None:
                out[name] = from_host(val, device=device, dtype=dt)
        return out


def _release_label(value) -> str | None:
    if isinstance(value, str):
        return value.strip().strip("\"'").strip().lower().removeprefix("gaia ") or None
    return None


def _is_corrected(value) -> bool:
    if isinstance(value, str):
        return value.strip().strip("\"'").lower() in ("true", "t")
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _restore_metadata(batch: XPBatch, attributes: dict) -> None:
    release = _release_label(attributes.get("data_release") or attributes.get("release"))
    if release is not None:
        batch.release = release
    if _INPUT_CORRECTED in attributes:
        batch.input_corrected = _is_corrected(attributes[_INPUT_CORRECTED])


def _csv_metadata_path(path: Path) -> Path:
    uncompressed = path.with_suffix("") if path.suffix.lower() == ".gz" else path
    return uncompressed.with_name(f"{uncompressed.stem}_metadata.csv")


def _read_csv_metadata(stream) -> dict[str, str]:
    return {
        row["field"]: row["value"] for row in csv.DictReader(stream)
        if row.get("field") in ("data_release", "release", _INPUT_CORRECTED) and "value" in row
    }


def _csv_preamble(lines) -> tuple[int, dict[str, str]]:
    count = 0
    metadata = {}
    for line in lines:
        content = line.lstrip()
        if not content.startswith(b"#"):
            break
        count += 1
        key, _, value = content[1:].strip().partition(b":")
        if key in (b"data_release", _INPUT_CORRECTED.encode()):
            metadata[key.decode()] = value.decode("utf-8", errors="replace")
    return count, metadata


def _strip_brackets(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == "[" and s[-1] == "]") or (s[0] == "(" and s[-1] == ")")):
        return s[1:-1].strip()
    return ""


def parse_array_column(values: pa.Array | pa.ChunkedArray | list, width: int | None = None) -> np.ndarray:
    """``"[a, b, ...]"`` strings (or nulls/empties/NaNs) -> ``[n, width]`` float64, NaN rows."""
    strings = values if isinstance(values, list) else values.to_pylist()
    cleaned: list[tuple[int, str]] = []
    for i, raw in enumerate(strings):
        if not isinstance(raw, str):
            continue
        inner = _strip_brackets(raw)
        if inner:
            cleaned.append((i, inner))
    if not cleaned:
        w = 0 if width is None else width
        return np.full((len(strings), w), np.nan)
    if width is None:
        width = cleaned[0][1].count(",") + 1
    for row, inner in cleaned:
        count = inner.count(",") + 1
        if count != width:
            raise ValueError(f"array column row {row} has {count} values, expected {width}")
    out = np.full((len(strings), width), np.nan)
    text = ",".join(inner for _, inner in cleaned)
    if "null" in text or "NaN" in text or "nan" in text:
        tokens = text.replace("null", "nan").split(",")
        flat = np.array(tokens, dtype=np.float64)
    else:
        flat = np.fromstring(text, sep=",", dtype=np.float64)
    if flat.size != len(cleaned) * width:
        raise ValueError(f"array column has {flat.size} values for {len(cleaned)} rows of {width}")
    idx = [i for i, _ in cleaned]
    out[idx] = flat.reshape(len(cleaned), width)
    return out


def _pad_and_stack_bands(bp: np.ndarray, rp: np.ndarray, *, corr: bool = False) -> np.ndarray:
    """Stack ``[B, N_bp]`` and ``[B, N_rp]`` into ``[B, 2, N_max]`` (handles unequal widths)."""
    if bp.shape[1] == rp.shape[1]:
        return np.stack([bp, rp], axis=1)
    widths = (bp.shape[1], rp.shape[1])
    if corr:
        for width in widths:
            n = (math.isqrt(1 + 8 * width) + 1) // 2
            if n * (n - 1) // 2 != width:
                raise ValueError(f"invalid packed correlation width {width}")
    out = np.empty((bp.shape[0], 2, max(widths)), dtype=np.result_type(bp, rp))
    for k, (arr, width) in enumerate(zip((bp, rp), widths)):
        if width:
            # Row-packed lower triangles retain the same prefix at every larger width.
            band = out[:, k]
            band[:, :width] = arr
            band[:, width:] = 0.0
            band[~np.isfinite(arr).all(-1)] = np.nan
        else:
            out[:, k] = np.nan
    return out


def _extract_optional_meta(names, getter, n: int):
    solution_id = None
    for column in ("solution_id", "solutionId", "solutionid"):
        if column in names:
            solution_id = getter(column, -1, dtype=np.int64)
            break

    bf_id = None
    if "bp_basis_function_id" in names or "rp_basis_function_id" in names:
        bp_bf = (
            getter("bp_basis_function_id", -1, dtype=np.int64)
            if "bp_basis_function_id" in names
            else np.full(n, -1, dtype=np.int64)
        )
        rp_bf = (
            getter("rp_basis_function_id", -1, dtype=np.int64)
            if "rp_basis_function_id" in names
            else np.full(n, -1, dtype=np.int64)
        )
        bf_id = np.stack([bp_bf, rp_bf], axis=1)

    n_params = None
    if "bp_n_parameters" in names or "rp_n_parameters" in names:
        bp_np = getter("bp_n_parameters", np.nan) if "bp_n_parameters" in names else np.full(n, 0)
        rp_np = getter("rp_n_parameters", np.nan) if "rp_n_parameters" in names else np.full(n, 0)
        n_params = np.stack(
            [np.nan_to_num(bp_np, nan=0).astype(np.int64), np.nan_to_num(rp_np, nan=0).astype(np.int64)],
            axis=1,
        )
    return solution_id, bf_id, n_params


def _covariance_errors(values: np.ndarray, n: int, sigma) -> tuple[np.ndarray, np.ndarray]:
    """Convert a DPAC normalized covariance to formal errors and packed correlations."""
    rows, cols = np.tril_indices(n, -1)
    i = np.arange(n)
    if values.shape[1] == 0:
        return np.full((len(values), n), np.nan), np.full((len(values), len(rows)), np.nan)
    if values.shape[1] == n * (n + 1) // 2:
        diagonal = values[:, (i + 1) * (i + 2) // 2 - 1]
        lower = values[:, rows * (rows + 1) // 2 + cols]
    elif values.shape[1] == n * n:
        diagonal = values[:, i * (n + 1)]
        lower = values[:, rows * n + cols]
    elif values.shape[1] == len(rows):
        diagonal = np.broadcast_to(np.where(np.isfinite(values).all(-1, keepdims=True), 1, np.nan), (len(values), n))
        lower = values
    else:
        raise ValueError(f"covariance column has width {values.shape[1]} for {n} coefficients")
    stdev = np.sqrt(diagonal)
    denominator = stdev[:, rows] * stdev[:, cols]
    correlation = np.divide(lower, denominator, out=np.zeros_like(lower), where=denominator != 0)
    return stdev * sigma, correlation


def _assemble_batch(
    names: set[str],
    n: int,
    source_id: np.ndarray,
    arr_fn,
    scalar_fn,
    *,
    infer_widths: bool = False,
    require_std_relevant: bool = False,
    corr_dtype=None,
) -> XPBatch:
    """Shared column assembly for CSV/ECSV, Archive Parquet, DataFrame, and Astropy Tables."""
    solution_id, bf_id, n_params = _extract_optional_meta(names, scalar_fn, n)
    widths: list[int | None] = [None, None]
    if infer_widths and n_params is not None:
        for k in range(2):
            pos = n_params[:, k][n_params[:, k] > 0]
            if pos.size:
                widths[k] = int(pos[0])

    available = [f"{band}_coefficients" in names for band in BANDS]
    if not any(available):
        raise KeyError("no BP or RP coefficient columns present")

    def read_column(name: str, width: int | None = None):
        return arr_fn(name, width) if name in names else np.empty((n, 0))

    def have_columns(columns):
        return all(not exists or column in names for exists, column in zip(available, columns))

    c_bp = read_column("bp_coefficients", widths[0])
    c_rp = read_column("rp_coefficients", widths[1])
    coefficients = _pad_and_stack_bands(c_bp, c_rp)

    has_std = require_std_relevant or any(f"{b}_standard_deviation" in names for b in BANDS)
    std = (
        np.stack([scalar_fn(f"{b}_standard_deviation", np.nan) for b in BANDS], axis=1)
        if has_std
        else None
    )
    errors = None
    correlations = None
    has_errors = have_columns([f"{b}_coefficient_errors" for b in BANDS])
    has_correlations = have_columns([f"{b}_coefficient_correlations" for b in BANDS])
    covariance_columns = [
        f"{b}_covariance_matrix" if f"{b}_covariance_matrix" in names else f"{b}_coefficient_covariances"
        for b in BANDS
    ]
    if not (has_errors and has_correlations) and have_columns(covariance_columns):
        uncertainties = [
            _covariance_errors(read_column(col), width, std[:, k, None] if std is not None else 1.0)
            for k, (col, width) in enumerate(zip(covariance_columns, (c_bp.shape[1], c_rp.shape[1])))
        ]
        (e_bp, r_bp), (e_rp, r_rp) = uncertainties
        errors = _pad_and_stack_bands(e_bp, e_rp)
        correlations = _pad_and_stack_bands(r_bp, r_rp, corr=True)
    elif has_errors:
        e_bp = read_column("bp_coefficient_errors", c_bp.shape[1] or None)
        e_rp = read_column("rp_coefficient_errors", c_rp.shape[1] or None)
        errors = _pad_and_stack_bands(e_bp, e_rp)

    if correlations is None and has_correlations:
        w_r_bp = (
            c_bp.shape[1] * (c_bp.shape[1] - 1) // 2 if (infer_widths and c_bp.shape[1]) else None
        )
        w_r_rp = (
            c_rp.shape[1] * (c_rp.shape[1] - 1) // 2 if (infer_widths and c_rp.shape[1]) else None
        )
        r_bp = read_column("bp_coefficient_correlations", w_r_bp)
        r_rp = read_column("rp_coefficient_correlations", w_r_rp)
        correlations = _pad_and_stack_bands(r_bp, r_rp, corr=True)
    if correlations is not None and corr_dtype is not None:
        correlations = correlations.astype(corr_dtype, copy=False)
    has_rel = require_std_relevant or any(f"{b}_n_relevant_bases" in names for b in BANDS)
    relevant = (
        np.nan_to_num(
            np.stack([scalar_fn(f"{b}_n_relevant_bases", 0) for b in BANDS], axis=1)
        ).astype(np.int16)
        if has_rel
        else None
    )
    if require_std_relevant and n_params is None:
        n_params = np.broadcast_to(
            np.array([[c_bp.shape[1], c_rp.shape[1]]], dtype=np.int64), (n, 2)
        ).copy()

    return XPBatch(
        source_id=source_id,
        coefficients=coefficients,
        errors=errors,
        correlations=correlations,
        standard_deviation=std,
        n_relevant=relevant,
        solution_id=solution_id,
        basis_function_id=bf_id,
        n_parameters=n_params,
    )


def _arrow_scalar(table: pa.Table, name: str, fill: float, *, dtype=np.float64) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, fill, dtype=dtype)
    col = table[name]
    if dtype == np.int64:
        if pa.types.is_floating(col.type):
            arr = col.to_numpy(zero_copy_only=False)
            return np.where(np.isfinite(arr), arr, fill).astype(np.int64)
        col = col.cast(pa.int64())
        if col.null_count:
            col = col.fill_null(fill)
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=dtype)


def read_xp_continuous(path: str | Path | bytes, *, corr_dtype=np.float32) -> XPBatch:
    """One bulk ``XpContinuousMeanSpectrum_*.csv(.gz)`` file or raw CSV/ECSV bytes -> ``XPBatch``."""
    array_columns = [
        f"{b}_{k}"
        for b in BANDS
        for k in (
            "coefficients", "coefficient_errors", "coefficient_correlations",
            "coefficient_covariances", "covariance_matrix",
        )
    ]
    compression = None
    if isinstance(path, (bytes, bytearray, memoryview)):
        raw = bytes(path)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        skip, metadata = _csv_preamble(io.BytesIO(raw))
        src: Path | io.BytesIO = io.BytesIO(raw)
    else:
        p = Path(path)
        src = p
        compression = "gzip" if p.suffix.lower() == ".gz" else None
        opener = gzip.open if compression else open
        with opener(p, "rb") as handle:
            skip, metadata = _csv_preamble(handle)
        companion = _csv_metadata_path(p)
        if p.name.lower().endswith((".csv", ".csv.gz")) and companion.is_file():
            with companion.open(encoding="utf-8", newline="") as handle:
                metadata.update(_read_csv_metadata(handle))
    with pa.input_stream(src, compression=compression) as stream:
        table = pacsv.read_csv(
            stream,
            read_options=pacsv.ReadOptions(skip_rows=skip, block_size=1 << 26),
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in array_columns},
                strings_can_be_null=True,
            ),
        )
    n = table.num_rows
    names = set(table.column_names)

    batch = _assemble_batch(
        names,
        n,
        np.asarray(table["source_id"].to_numpy(), dtype=np.int64),
        lambda col, w=None: parse_array_column(table[col], w),
        lambda name, fill, **kw: _arrow_scalar(table, name, fill, **kw),
        infer_widths=True,
        require_std_relevant=True,
        corr_dtype=corr_dtype,
    )
    _restore_metadata(batch, metadata)
    return batch


def to_parquet(batch: XPBatch, path: str | Path, *, float_dtype=np.float32) -> Path:
    """Write compact Parquet with Zstandard compression inside the container."""
    path = Path(path)
    if path.suffix.lower() == ".gz":
        raise ValueError("to_parquet writes a Parquet container directly; use a .parquet suffix")

    def fixed(array: np.ndarray, dtype) -> pa.FixedSizeListArray:
        width = math.prod(array.shape[1:])
        flat = np.ascontiguousarray(array.reshape(-1), dtype=dtype)
        if width == 0:
            return pa.array([[]] * len(batch), type=pa.list_(pa.from_numpy_dtype(dtype), 0))
        return pa.FixedSizeListArray.from_arrays(pa.array(flat), width)

    cols: dict[str, pa.Array] = {
        "source_id": pa.array(batch.source_id, pa.int64()),
        "coefficients": fixed(batch.coefficients, np.float64),
    }
    if batch.errors is not None:
        cols["errors"] = fixed(batch.errors, float_dtype)
    if batch.correlations is not None:
        cols["correlations"] = fixed(batch.correlations, float_dtype)
    if batch.standard_deviation is not None:
        cols["standard_deviation"] = fixed(batch.standard_deviation, np.float64)
    if batch.n_relevant is not None:
        cols["n_relevant"] = fixed(batch.n_relevant, np.int16)
    if batch.solution_id is not None:
        cols["solution_id"] = pa.array(batch.solution_id, pa.int64())
    if batch.basis_function_id is not None:
        cols["basis_function_id"] = fixed(batch.basis_function_id, np.int64)
    if batch.n_parameters is not None:
        cols["n_parameters"] = fixed(batch.n_parameters, np.int16)

    metadata = {}
    if batch.release is not None:
        metadata[b"torchgaiaxp.release"] = batch.release.encode()
    if batch.input_corrected:
        metadata[_INPUT_CORRECTED.encode()] = b"true"
    table = pa.table(cols, metadata=metadata or None)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def _arrow_array(col: pa.ChunkedArray | pa.Array) -> pa.Array:
    if isinstance(col, pa.ChunkedArray):
        return col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
    return col


def _fixed_list_to_numpy(arr: pa.FixedSizeListArray, dtype=None, *, missing=np.nan) -> np.ndarray:
    width = arr.type.list_size
    # Physical children include null parent slots and slice offsets.
    values = arr.values.slice(arr.offset * width, len(arr) * width)
    if dtype is not None and np.dtype(dtype).kind in "iu" and values.null_count:
        values = values.fill_null(missing)
    out = np.asarray(values.to_numpy(zero_copy_only=False), dtype=dtype).reshape(len(arr), width)
    if arr.null_count:
        if dtype is None and out.dtype.kind in "iu" and np.isnan(missing):
            out = out.astype(np.float64)
        if not out.flags.writeable:
            out = out.copy()
        out[arr.is_null().to_numpy(zero_copy_only=False)] = missing
    return out


def _arrow_list_to_numpy(col: pa.ChunkedArray | pa.Array, width: int | None = None) -> np.ndarray:
    """Extract Arrow List / FixedSizeList / string column to dense ``[B, width]`` float64."""
    arr = _arrow_array(col)
    if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
        return parse_array_column(arr, width)
    if pa.types.is_fixed_size_list(arr.type):
        if width is not None and arr.type.list_size != width and arr.null_count < len(arr):
            raise ValueError(
                f"array column has {arr.type.list_size} values, expected {width}"
            )
        return _fixed_list_to_numpy(arr, np.float64)
    if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        offsets = arr.offsets.to_numpy(zero_copy_only=False)
        lengths = np.diff(offsets)
        is_null = (
            arr.is_null().to_numpy(zero_copy_only=False)
            if arr.null_count
            else np.zeros(len(arr), dtype=bool)
        )
        non_empty = ~is_null & (lengths > 0)
        pos = lengths[non_empty]
        w = int(pos[0]) if (width is None and pos.size) else (width or 0)
        if not pos.size:
            return np.full((len(arr), w), np.nan, dtype=np.float64)
        bad = np.flatnonzero(non_empty & (lengths != w))
        if bad.size:
            row = int(bad[0])
            raise ValueError(
                f"array column row {row} has {int(lengths[row])} values, expected {w}"
            )
        valid = non_empty
        values = arr.values.to_numpy(zero_copy_only=False)
        span = values[offsets[0] : offsets[-1]]
        if valid.all():
            return np.asarray(span, dtype=np.float64).reshape(len(arr), w)
        out = np.full((len(arr), w), np.nan, dtype=np.float64)
        if (lengths[~valid] == 0).all():
            out[valid] = span.reshape(np.count_nonzero(valid), w)
        else:
            # Null parents may retain children.
            for i in np.flatnonzero(valid):
                out[i] = values[offsets[i] : offsets[i + 1]]
        return out
    raise TypeError(f"unsupported Arrow array column type: {arr.type}")


def _pa_table_to_batch(
    table: pa.Table,
    *,
    corr_dtype=None,
    lower_names: bool = False,
) -> XPBatch:
    """Convert a PyArrow ``Table`` (Archive Parquet or ``torchfits.table.read``) -> ``XPBatch``."""
    if lower_names:
        lowered = [c.lower() for c in table.column_names]
        if lowered != table.column_names:
            table = table.rename_columns(lowered)
    names = set(table.column_names)
    if "bp_coefficients" not in names and "coefficients" in names:
        return _compact_pa_table_to_batch(table)
    n = table.num_rows

    batch = _assemble_batch(
        names,
        n,
        np.asarray(table["source_id"].to_numpy(), dtype=np.int64),
        lambda col, w=None: _arrow_list_to_numpy(table[col], w),
        lambda name, fill, **kw: _arrow_scalar(table, name, fill, **kw),
        corr_dtype=corr_dtype,
    )
    metadata = table.schema.metadata or {}
    for key in (b"PANDAS_ATTRS", b"gaiaxpy_metadata"):
        try:
            attrs = json.loads(metadata.get(key, b"{}"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(attrs, dict):
            _restore_metadata(batch, attrs)
    return batch


def _compact_pa_table_to_batch(table: pa.Table) -> XPBatch:
    names = set(table.column_names)
    n = table.num_rows

    def matrix(name, shape_fn, dtype=None, *, missing=np.nan):
        col = _arrow_array(table[name])
        values = _fixed_list_to_numpy(col, dtype, missing=missing)
        return values.reshape(n, *shape_fn(col.type.list_size))

    coeff = matrix("coefficients", lambda w: (2, w // 2), np.float64)
    n_bases = coeff.shape[-1]
    n_corr = n_bases * (n_bases - 1) // 2
    metadata = table.schema.metadata or {}
    release = metadata.get(b"torchgaiaxp.release")
    return XPBatch(
        source_id=table["source_id"].to_numpy(),
        coefficients=coeff,
        errors=matrix("errors", lambda w: (2, w // 2), np.float64) if "errors" in names else None,
        correlations=(
            matrix("correlations", lambda w: (2, n_corr)) if "correlations" in names else None
        ),
        standard_deviation=(
            matrix("standard_deviation", lambda w: (2,), np.float64)
            if "standard_deviation" in names
            else None
        ),
        n_relevant=(
            matrix("n_relevant", lambda w: (2,), np.int16, missing=0) if "n_relevant" in names else None
        ),
        solution_id=_arrow_scalar(table, "solution_id", -1, dtype=np.int64) if "solution_id" in names else None,
        basis_function_id=(
            matrix("basis_function_id", lambda w: (2,), np.int64, missing=-1)
            if "basis_function_id" in names
            else None
        ),
        n_parameters=(
            matrix("n_parameters", lambda w: (2,), np.int64, missing=0) if "n_parameters" in names else None
        ),
        release=release.decode() if release else None,
        input_corrected=metadata.get(_INPUT_CORRECTED.encode()) == b"true",
    )


def _parquet_source(path: str | Path | bytes):
    if isinstance(path, (bytes, bytearray, memoryview)):
        raw = bytes(path)
        return pa.BufferReader(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    if Path(path).suffix.lower() == ".gz":
        with gzip.open(path, "rb") as stream:
            return pa.BufferReader(stream.read())
    return path


def read_parquet(path: str | Path | bytes) -> XPBatch:
    """Read a torchgaiaxp Parquet file (or fall back to Archive Parquet schema)."""
    return _pa_table_to_batch(pq.read_table(_parquet_source(path)))


def read_archive_parquet(path: str | Path | bytes, *, corr_dtype=None) -> XPBatch:
    """Read official ESA Gaia Archive Parquet / VOParquet XP files."""
    return _pa_table_to_batch(pq.read_table(_parquet_source(path)), corr_dtype=corr_dtype)


def _df_array_col(series, width: int | None = None) -> np.ndarray:
    vals = (
        series.to_numpy(dtype=object, na_value=None) if hasattr(series, "to_numpy") else list(series)
    )
    arrays: list[tuple[int, np.ndarray]] = []
    for i, v in enumerate(vals):
        if _is_missing_scalar(v):
            continue
        if isinstance(v, str):
            inner = _strip_brackets(v)
            if not inner:
                continue
            arr = np.fromstring(inner.replace("null", "nan"), sep=",", dtype=np.float64)
        else:
            arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            continue
        arrays.append((i, arr))
    if not arrays:
        return np.full((len(vals), width or 0), np.nan, dtype=np.float64)
    if width is None:
        width = arrays[0][1].size
    out = np.full((len(vals), width), np.nan, dtype=np.float64)
    for i, arr in arrays:
        if arr.size != width:
            raise ValueError(f"array column row {i} has {arr.size} values, expected {width}")
        out[i] = arr
    return out


def from_dataframe(df) -> XPBatch:
    """Convert a GaiaXPy-style ``pandas.DataFrame`` -> ``XPBatch``."""
    n = len(df)
    cols = set(df.columns)

    def _num(name: str, fill: float, *, dtype=np.float64) -> np.ndarray:
        if name not in cols:
            return np.full(n, fill, dtype=dtype)
        return df[name].to_numpy(dtype=dtype, na_value=fill if dtype == np.int64 else np.nan)

    batch = _assemble_batch(
        cols,
        n,
        df["source_id"].to_numpy(dtype=np.int64),
        lambda col, w=None: _df_array_col(df[col], w),
        _num,
    )
    _restore_metadata(batch, df.attrs)
    return batch


def read_avro(path: str | Path | bytes) -> XPBatch:
    """Read DPAC or tabular XP Avro, decoding records in bounded groups."""
    import pandas as pd
    from fastavro import reader

    spec_fields = {
        "basis_function_id": "basisFunctionSetDefId",
        "n_relevant_bases": "NRelevantBases",
    }
    solution_fields = {
        "n_parameters": "numberOfParameters",
        "standard_deviation": "standardDeviation",
        "coefficients": "parameters",
        "coefficient_covariances": "covariance",
    }

    def dpac_row(record):
        solution_id = record.get("solutionId")
        row = {"source_id": record["sourceId"], "solution_id": -1 if solution_id is None else solution_id}
        for band in BANDS:
            spec = record[f"{band}Spec"] or {}
            solution = spec.get("solution") or {}
            row.update({f"{band}_{name}": spec.get(key) for name, key in spec_fields.items()})
            row.update({f"{band}_{name}": solution.get(key) for name, key in solution_fields.items()})
        return row

    with (
        io.BytesIO(bytes(path))
        if isinstance(path, (bytes, bytearray, memoryview))
        else Path(path).open("rb")
    ) as stream:
        records = reader(stream)
        fields = [field["name"] for field in records.writer_schema["fields"]]
        rows = iter(records)
        if "source_id" not in fields:
            fields = ["source_id", "solution_id"] + [
                f"{band}_{name}" for band in BANDS for name in spec_fields | solution_fields
            ]
            rows = map(dpac_row, rows)

        batches = []
        while chunk := list(islice(rows, _AVRO_CHUNK_ROWS)):
            frame = pd.DataFrame(chunk, columns=fields, dtype=object)
            batch = from_dataframe(frame)
            _restore_metadata(batch, records.metadata)
            batches.append(batch)
            del chunk, frame
        if batches:
            return concat_batches(batches)
        batch = from_dataframe(pd.DataFrame(columns=fields, dtype=object))
        _restore_metadata(batch, records.metadata)
        return batch


def to_dataframe(batch_or_xp):
    """Convert an :class:`XPBatch` or :class:`XPSpectra` -> GaiaXPy-compatible ``pandas.DataFrame``."""
    import pandas as pd

    batch = _as_batch(batch_or_xp)
    n_b = batch.coefficients.shape[-1]
    rows = []
    for i in range(len(batch)):
        row: dict = {"source_id": int(batch.source_id[i])}
        if batch.solution_id is not None:
            row["solution_id"] = int(batch.solution_id[i])
        for k, b in enumerate(BANDS):
            present = bool(n_b > 0 and np.isfinite(batch.coefficients[i, k]).all())
            nk = (
                int(batch.n_parameters[i, k])
                if batch.n_parameters is not None
                else (n_b if present else 0)
            )
            w_slice = nk if (present and 0 < nk < n_b) else n_b
            row[f"{b}_coefficients"] = batch.coefficients[i, k, :w_slice] if present else np.nan
            if batch.errors is not None:
                row[f"{b}_coefficient_errors"] = (
                    batch.errors[i, k, :w_slice] if present else np.nan
                )
            if batch.correlations is not None:
                if present:
                    n_corr = w_slice * (w_slice - 1) // 2
                    corr_val = batch.correlations[i, k, :n_corr].astype(np.float64)
                else:
                    corr_val = np.nan
                row[f"{b}_coefficient_correlations"] = corr_val
            row[f"{b}_n_parameters"] = (
                int(batch.n_parameters[i, k]) if batch.n_parameters is not None else (n_b if present else np.nan)
            )
            if batch.standard_deviation is not None:
                row[f"{b}_standard_deviation"] = (
                    float(batch.standard_deviation[i, k]) if present else np.nan
                )
            if batch.n_relevant is not None:
                row[f"{b}_n_relevant_bases"] = int(batch.n_relevant[i, k]) if present else np.nan
            if batch.basis_function_id is not None:
                row[f"{b}_basis_function_id"] = (
                    int(batch.basis_function_id[i, k]) if present else np.nan
                )
        rows.append(row)
    columns = ["source_id"]
    if batch.solution_id is not None:
        columns.append("solution_id")
    for band in BANDS:
        columns.extend(f"{band}_{name}" for name, attribute in (
            ("coefficients", batch.coefficients),
            ("coefficient_errors", batch.errors),
            ("coefficient_correlations", batch.correlations),
            ("n_parameters", batch.coefficients),
            ("standard_deviation", batch.standard_deviation),
            ("n_relevant_bases", batch.n_relevant),
            ("basis_function_id", batch.basis_function_id),
        ) if attribute is not None)
    frame = pd.DataFrame(rows, columns=columns)
    if batch.release is not None:
        frame.attrs["data_release"] = batch.release.upper()
    if batch.input_corrected:
        frame.attrs[_INPUT_CORRECTED] = True
    return frame


def _as_batch(batch_or_xp) -> XPBatch:
    """Coerce ``XPBatch`` or ``XPSpectra`` -> host ``XPBatch``."""
    if isinstance(batch_or_xp, XPBatch):
        return batch_or_xp
    xp = batch_or_xp
    return XPBatch(
        source_id=(
            xp.source_id.detach().cpu().numpy()
            if xp.source_id is not None
            else np.arange(len(xp), dtype=np.int64)
        ),
        coefficients=xp.coefficients.detach().cpu().numpy(),
        errors=None if xp.errors is None else xp.errors.detach().cpu().numpy(),
        correlations=None if xp.correlations is None else xp.correlations.detach().cpu().numpy(),
        standard_deviation=(
            None
            if xp.standard_deviation is None
            else xp.standard_deviation.detach().cpu().numpy()
        ),
        n_relevant=None if xp.n_relevant is None else xp.n_relevant.detach().cpu().numpy(),
        solution_id=None if xp.solution_id is None else xp.solution_id.detach().cpu().numpy(),
        basis_function_id=(
            None if xp.basis_function_id is None else xp.basis_function_id.detach().cpu().numpy()
        ),
        n_parameters=None if xp.n_parameters is None else xp.n_parameters.detach().cpu().numpy(),
        release=getattr(xp, "release", None),
        input_corrected=getattr(xp, "input_corrected", False),
    )


def _batch_to_archive_columns(batch_or_xp) -> dict[str, object]:
    """Flatten ``XPBatch`` or ``XPSpectra`` into Archive column arrays/Arrow lists."""
    batch = _as_batch(batch_or_xp)
    cols: dict[str, object] = {"source_id": np.asarray(batch.source_id, dtype=np.int64)}
    if batch.solution_id is not None:
        cols["solution_id"] = np.asarray(batch.solution_id, dtype=np.int64)
    for k, b in enumerate(BANDS):
        width = batch.coefficients.shape[-1]
        if batch.basis_function_id is not None:
            cols[f"{b}_basis_function_id"] = np.asarray(batch.basis_function_id[:, k], dtype=np.int64)
        if batch.n_parameters is not None:
            cols[f"{b}_n_parameters"] = np.asarray(batch.n_parameters[:, k], dtype=np.int64)
            width = int(batch.n_parameters[:, k].max(initial=0)) or width
        if batch.standard_deviation is not None:
            cols[f"{b}_standard_deviation"] = np.asarray(batch.standard_deviation[:, k], dtype=np.float64)
        if batch.n_relevant is not None:
            cols[f"{b}_n_relevant_bases"] = np.asarray(batch.n_relevant[:, k], dtype=np.int64)
        cols[f"{b}_coefficients"] = np.ascontiguousarray(batch.coefficients[:, k, :width], dtype=np.float64)
        if batch.errors is not None:
            cols[f"{b}_coefficient_errors"] = np.ascontiguousarray(batch.errors[:, k, :width], dtype=np.float64)
        if batch.correlations is not None:
            n_corr = width * (width - 1) // 2
            cols[f"{b}_coefficient_correlations"] = np.ascontiguousarray(
                batch.correlations[:, k, :n_corr], dtype=np.float64
            )
    return cols


def _arrow_table_to_fits_dict(table: pa.Table) -> dict[str, object]:
    cols: dict[str, object] = {}
    for name in table.column_names:
        col = _arrow_array(table[name])
        if pa.types.is_fixed_size_list(col.type):
            if col.null_count:
                cols[name] = _arrow_list_to_numpy(col)
            else:
                cols[name] = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size)
        elif pa.types.is_list(col.type) or pa.types.is_large_list(col.type):
            cols[name] = col
        else:
            cols[name] = col.to_numpy(zero_copy_only=False)
    return cols


def _tabular_to_columns(data) -> dict[str, object]:
    """Normalize ``XPBatch``, ``XPSpectra``, Arrow Table, Pandas DataFrame, or dict -> column dict."""
    if isinstance(data, XPBatch) or (
        hasattr(data, "coefficients") and isinstance(data.coefficients, torch.Tensor)
    ):
        return _batch_to_archive_columns(data)
    if isinstance(data, pa.Table):
        return _arrow_table_to_fits_dict(data)
    if isinstance(data, dict):
        return data
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        cols: dict[str, object] = {}
        for c in data.columns:
            series = data[c]
            first = next((v for v in series if not _is_missing_scalar(v)), None)
            if isinstance(first, (list, np.ndarray, tuple)) or (
                first is None and str(c).lower() in _KNOWN_ARRAY_COLUMNS
            ):
                rows = [
                    None if _is_missing_scalar(v) else np.asarray(v, np.float64).tolist()
                    for v in series
                ]
                lengths = {len(r) for r in rows if r is not None}
                if len(lengths) == 1 and all(r is not None for r in rows):
                    cols[c] = np.asarray(rows, dtype=np.float64)
                else:
                    cols[c] = pa.array(rows, type=pa.list_(pa.float64()))
            else:
                cols[c] = series.to_numpy()
        return cols
    raise TypeError(f"Unsupported FITS/VOTable data type: {type(data).__name__}")


def _astropy_table_to_batch(table) -> XPBatch:
    names = set(table.colnames)
    lower = {c.lower(): c for c in table.colnames}
    n = len(table)

    def _masked_col(name: str, fill: float, *, dtype=np.float64) -> np.ndarray:
        orig = lower.get(name)
        if orig is None:
            return np.full(n, fill, dtype=dtype)
        ma = np.ma.asarray(table[orig])
        if dtype == np.int64 and ma.dtype.kind == "f":
            filled = ma.filled(np.nan)
            return np.where(np.isfinite(filled), filled, fill).astype(np.int64)
        return np.asarray(ma.filled(fill), dtype=dtype)

    def _masked_arr(name: str) -> np.ndarray:
        col = table[lower[name]]
        if hasattr(col, "filled"):
            arr = np.asarray(col.filled(np.nan), dtype=np.float64)
            if arr.ndim == 2:
                return arr
        return _df_array_col(col.tolist() if hasattr(col, "tolist") else list(col))

    return _assemble_batch(
        {c.lower() for c in names},
        n,
        np.asarray(table[lower["source_id"]], dtype=np.int64),
        lambda col, _w=None: _masked_arr(col),
        _masked_col,
    )


def read_fits(
    path: str | Path,
    *,
    hdu: int | str = 1,
    columns: list[str] | None = None,
    where: str | None = None,
) -> XPBatch:
    """Read an Archive FITS XP table (``torchfits`` primary, ``astropy`` fallback)."""
    try:
        import torchfits
    except ImportError:
        torchfits = None

    if torchfits is not None:
        table = torchfits.table.read(str(path), hdu=hdu, columns=columns, where=where)
        batch = _pa_table_to_batch(table, lower_names=True)
        header = torchfits.read_header(str(path), hdu=hdu)
        _restore_metadata(batch, {"release": header.get("RELEASE"), _INPUT_CORRECTED: header.get(_FITS_CORRECTED)})
        return batch

    if where is not None or columns is not None:
        raise NotImplementedError("FITS columns and where require the torchfits backend")
    try:
        from astropy.table import Table
    except ImportError as exc:
        raise ImportError(
            "torchfits (or astropy fallback) is required to read FITS files: pip install torchfits"
        ) from exc
    table = Table.read(path, format="fits", hdu=hdu)
    batch = _astropy_table_to_batch(table)
    _restore_metadata(batch, {
        "release": table.meta.get("RELEASE"), _INPUT_CORRECTED: table.meta.get(_FITS_CORRECTED),
    })
    return batch


def write_fits(
    data,
    path: str | Path,
    *,
    extname: str | None = None,
    header: dict | None = None,
    overwrite: bool = True,
) -> Path:
    """Write ``XPBatch``, ``XPSpectra``, DataFrame, Arrow Table, or dict to FITS (``torchfits`` primary)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    attributes = getattr(data, "attrs", {})
    release = getattr(data, "release", None) or _release_label(attributes.get("data_release"))
    corrected = getattr(data, "input_corrected", _is_corrected(attributes.get(_INPUT_CORRECTED)))
    header = dict(header or {})
    if release is not None:
        header.setdefault("RELEASE", release.upper())
    if corrected:
        header.setdefault(_FITS_CORRECTED, True)
    cols = _tabular_to_columns(data)
    # torchfits C++ writer takes numpy arrays cleanly; convert Arrow arrays/lists when writing.
    try:
        import torchfits
    except ImportError:
        torchfits = None

    if torchfits is not None:
        pa_or_dict: dict[str, object] | pa.Table
        if any(isinstance(v, (pa.Array, pa.ChunkedArray)) for v in cols.values()):
            pa_cols = {
                k: (v if isinstance(v, (pa.Array, pa.ChunkedArray)) else pa.array(v.tolist() if isinstance(v, np.ndarray) and v.ndim == 2 else v))
                for k, v in cols.items()
            }
            pa_or_dict = pa.table(pa_cols)
        else:
            pa_or_dict = cols
        torchfits.table.write(
            str(p),
            pa_or_dict,
            extname=extname,
            header=header,
            overwrite=overwrite,
        )
        return p

    try:
        from astropy.table import Table
    except ImportError as exc:
        raise ImportError(
            "torchfits (or astropy fallback) is required to write FITS files: pip install torchfits"
        ) from exc
    at_cols = {}
    for k, v in cols.items():
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            if (
                pa.types.is_list(v.type)
                or pa.types.is_large_list(v.type)
                or pa.types.is_fixed_size_list(v.type)
            ):
                items = [
                    np.empty(0, dtype=np.float64) if row is None else np.asarray(row, dtype=np.float64)
                    for row in v.to_pylist()
                ]
                if items:
                    arr = np.empty(len(items), dtype=object)
                    arr[:] = items
                    at_cols[k] = arr
                else:
                    at_cols[k] = np.empty((0, 0), dtype=np.float64)
            else:
                at_cols[k] = v.to_numpy(zero_copy_only=False)
        else:
            at_cols[k] = v
    tbl = Table(at_cols)
    if extname:
        tbl.meta["EXTNAME"] = extname
    if header:
        tbl.meta.update(header)
    tbl.write(p, format="fits", overwrite=overwrite)
    return p


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _parse_votable_cell_array(raw: str) -> np.ndarray:
    s = raw.strip()
    if not s:
        return np.empty(0, dtype=np.float64)
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        s = s[1:-1].strip()
    if not s:
        return np.empty(0, dtype=np.float64)
    if "," in s:
        return np.fromstring(s.replace("null", "nan"), sep=",", dtype=np.float64)
    return np.fromstring(s.replace("null", "nan"), sep=" ", dtype=np.float64)


def _read_votable_xml(
    xml_bytes: bytes, *, params: dict[str, str] | None = None
) -> tuple[list[str], dict[str, dict], list[list[str]], bool]:
    root = ET.fromstring(xml_bytes)
    table_el = None
    for el in root.iter():
        if _strip_ns(el.tag) == "TABLE":
            table_el = el
            break
    if table_el is None:
        raise ValueError("No <TABLE> element found in VOTable")

    has_binary = any(_strip_ns(el.tag) in ("BINARY", "BINARY2") for el in table_el.iter())
    fields_meta: list[str] = []
    field_specs: dict[str, dict] = {}
    rows: list[list[str]] = []
    for child in table_el:
        tag = _strip_ns(child.tag)
        if tag == "FIELD":
            name = child.attrib["name"].lower()
            fields_meta.append(name)
            field_specs[name] = {
                "datatype": child.attrib.get("datatype", "char"),
                "arraysize": child.attrib.get("arraysize", ""),
            }
        elif tag == "PARAM" and params is not None:
            name = child.attrib.get("name", "").lower()
            if name:
                params[name] = child.attrib.get("value", "")
        elif tag == "DATA":
            for td_node in child:
                if _strip_ns(td_node.tag) == "TABLEDATA":
                    for tr in td_node:
                        if _strip_ns(tr.tag) == "TR":
                            rows.append([(td.text or "") for td in tr if _strip_ns(td.tag) == "TD"])
    return fields_meta, field_specs, rows, has_binary


def read_votable(path: str | Path | bytes) -> XPBatch:
    """Read an Archive VOTable/XML XP table (native XML ``TABLEDATA``; ``astropy`` fallback for BINARY)."""
    if isinstance(path, (bytes, bytearray, memoryview)):
        raw = bytes(path)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
    else:
        p = Path(path)
        raw = gzip.decompress(p.read_bytes()) if p.suffix.lower() == ".gz" else p.read_bytes()

    params: dict[str, str] = {}
    fields_list, _field_specs, rows, has_binary = _read_votable_xml(raw, params=params)
    if not has_binary:
        n = len(rows)
        col_idx = {name: i for i, name in enumerate(fields_list)}
        names = set(fields_list)

        def _scalar(name: str, fill: float, *, dtype=np.float64) -> np.ndarray:
            if name not in col_idx:
                return np.full(n, fill, dtype=dtype)
            idx = col_idx[name]
            out = np.full(n, fill, dtype=dtype)
            for r_i, row in enumerate(rows):
                if idx < len(row):
                    val = row[idx].strip()
                    if val and val.lower() not in ("nan", "null"):
                        if dtype == np.int64 and ("." in val or "e" in val.lower()):
                            out[r_i] = int(float(val))
                        else:
                            out[r_i] = dtype(val)
            return out

        def _arr(name: str, width: int | None = None) -> np.ndarray:
            idx = col_idx[name]
            parsed: list[tuple[int, np.ndarray]] = []
            for r_i, row in enumerate(rows):
                if idx < len(row):
                    arr = _parse_votable_cell_array(row[idx])
                    if arr.size:
                        parsed.append((r_i, arr))
            if not parsed:
                return np.full((n, width or 0), np.nan, dtype=np.float64)
            w = width or parsed[0][1].size
            out = np.full((n, w), np.nan, dtype=np.float64)
            for r_i, arr in parsed:
                if arr.size != w:
                    raise ValueError(f"array column row {r_i} has {arr.size} values, expected {w}")
                out[r_i] = arr
            return out

        sid_idx = col_idx["source_id"]
        sids = np.array([int(r[sid_idx].strip()) for r in rows], dtype=np.int64)
        batch = _assemble_batch(names, n, sids, _arr, _scalar)
    else:
        try:
            from astropy.io.votable import parse_single_table
        except ImportError as exc:
            raise ImportError(
                "astropy is required to read BINARY/BINARY2 VOTables: pip install 'torchgaiaxp[votable]'"
            ) from exc
        batch = _astropy_table_to_batch(parse_single_table(io.BytesIO(raw)).to_table())
    _restore_metadata(batch, params)
    return batch


def write_votable(
    data,
    path: str | Path,
    *,
    params: dict[str, str] | None = None,
    overwrite: bool = True,
) -> Path:
    """Write ``XPBatch``, ``XPSpectra``, DataFrame, Arrow Table, or dict to XML VOTable ``TABLEDATA``."""
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Output file exists and overwrite=False: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    attributes = getattr(data, "attrs", {})
    release = getattr(data, "release", None) or _release_label(attributes.get("data_release"))
    corrected = getattr(data, "input_corrected", _is_corrected(attributes.get(_INPUT_CORRECTED)))
    params = dict(params or {})
    if release is not None:
        params.setdefault("data_release", release.upper())
    if corrected:
        params.setdefault(_INPUT_CORRECTED, "true")
    cols = _tabular_to_columns(data)
    col_names = list(cols.keys())
    n_rows = len(next(iter(cols.values()))) if col_names else 0

    vot = ET.Element(
        "VOTABLE",
        {"version": "1.4", "xmlns": "http://www.ivoa.net/xml/VOTable/v1.3"},
    )
    res = ET.SubElement(vot, "RESOURCE", {"type": "results"})
    tbl = ET.SubElement(res, "TABLE")
    if params:
        for pk, pv in params.items():
            ET.SubElement(tbl, "PARAM", {"name": str(pk), "datatype": "char", "arraysize": "*", "value": str(pv)})

    converted: dict[str, list[str]] = {}
    for name in col_names:
        raw_col = cols[name]
        if isinstance(raw_col, (pa.Array, pa.ChunkedArray)):
            vals = raw_col.to_pylist()
            dtype_str, arraysize = "double", "*"
            cells = [" ".join(repr(float(x)) for x in v) if v is not None else "" for v in vals]
        else:
            arr = np.asarray(raw_col)
            if arr.ndim == 2:
                is_float = arr.dtype.kind == "f"
                dtype_str = "double" if is_float else "long"
                arraysize = str(arr.shape[1])
                if is_float:
                    cells = [
                        " ".join(repr(float(x)) for x in row) if np.all(np.isfinite(row)) else ""
                        for row in arr
                    ]
                else:
                    cells = [" ".join(str(int(x)) for x in row) for row in arr]
            elif arr.dtype.kind in ("i", "u"):
                dtype_str = "long" if arr.dtype.itemsize >= 8 else "int"
                arraysize = ""
                cells = [str(int(x)) for x in arr]
            elif arr.dtype.kind == "b":
                dtype_str, arraysize = "boolean", ""
                cells = ["true" if x else "false" for x in arr]
            elif arr.dtype.kind == "f":
                dtype_str, arraysize = "double", ""
                cells = [repr(float(x)) if np.isfinite(x) else "" for x in arr]
            else:
                dtype_str, arraysize = "char", "*"
                cells = ["" if v is None else str(v) for v in arr.tolist()]
        attrib = {"name": name, "datatype": dtype_str}
        if arraysize:
            attrib["arraysize"] = arraysize
        ET.SubElement(tbl, "FIELD", attrib)
        converted[name] = cells

    data_el = ET.SubElement(tbl, "DATA")
    td_el = ET.SubElement(data_el, "TABLEDATA")
    for r_i in range(n_rows):
        tr = ET.SubElement(td_el, "TR")
        for name in col_names:
            cell = ET.SubElement(tr, "TD")
            cell.text = converted[name][r_i]

    ET.indent(vot, space="  ")
    xml_bytes = b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(vot, encoding="utf-8")
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "wb") as gz:
            gz.write(xml_bytes)
    else:
        p.write_bytes(xml_bytes)
    return p


def concat_batches(batches: list[XPBatch]) -> XPBatch:
    """Concatenate compatible batches, filling optional measurements only where missing."""
    if not batches:
        raise ValueError("cannot concatenate an empty list of XPBatch")
    if len(batches) == 1:
        return batches[0]
    if len({batch.input_corrected for batch in batches}) != 1:
        raise ValueError("cannot mix raw and already corrected XP coefficients")
    releases = {parse_release(batch.release) for batch in batches if batch.release is not None}
    if len(releases) > 1:
        raise ValueError(f"cannot concatenate mixed Gaia releases: {sorted(releases)}")
    release = next(iter(releases), None)
    n_max = max(b.coefficients.shape[-1] for b in batches)
    c_max = n_max * (n_max - 1) // 2

    def _pad_3d(arr: np.ndarray, width: int) -> np.ndarray:
        if arr.shape[-1] == width:
            return arr
        out = np.full((arr.shape[0], 2, width), np.nan, dtype=arr.dtype)
        if arr.shape[-1]:
            present = np.isfinite(arr).all(-1)
            out[present] = 0.0
            out[..., :arr.shape[-1]][present] = arr[present]
        return out

    def _cat_opt(attr: str, pad_width: int | None = None, *, missing=np.nan):
        values = [getattr(batch, attr) for batch in batches]
        prototype = next((v for v in values if v is not None), None)
        if prototype is None:
            return None
        shape = prototype.shape[1:] if pad_width is None else (2, pad_width)
        dtype = np.float64 if np.isnan(missing) and prototype.dtype.kind not in "fc" else prototype.dtype
        parts = []
        for batch, value in zip(batches, values):
            if value is None:
                value = np.full((len(batch), *shape), missing, dtype=dtype)
            elif pad_width is not None:
                value = _pad_3d(value, pad_width)
            parts.append(value)
        return np.concatenate(parts, axis=0)

    solution_id = _cat_opt("solution_id", missing=-1)
    n_parameters = _cat_opt("n_parameters", missing=0)
    # Validate known evidence before padding. Release can still be supplied by
    # the caller when constructing spectra from this batch.
    resolve_release(
        solution_id=solution_id, n_parameters=n_parameters, release=release, allow_unresolved=True
    )

    return XPBatch(
        source_id=np.concatenate([b.source_id for b in batches], axis=0),
        coefficients=np.concatenate([_pad_3d(b.coefficients, n_max) for b in batches], axis=0),
        errors=_cat_opt("errors", n_max),
        correlations=_cat_opt("correlations", c_max),
        standard_deviation=_cat_opt("standard_deviation"),
        n_relevant=_cat_opt("n_relevant", missing=0),
        solution_id=solution_id,
        basis_function_id=_cat_opt("basis_function_id", missing=-1),
        n_parameters=n_parameters,
        release=release,
        input_corrected=batches[0].input_corrected,
    )


def read_zip(path: str | Path | bytes, *, corr_dtype=np.float32) -> XPBatch:
    """Read and concatenate all XP spectrum files inside a ``.zip`` archive."""
    src = io.BytesIO(bytes(path)) if isinstance(path, (bytes, bytearray, memoryview)) else path
    batches: list[XPBatch] = []
    supported = (
        ".csv", ".csv.gz", ".ecsv", ".ecsv.gz", *_PARQUET_INPUT_SUFFIXES,
        ".fits", ".fit", ".fits.gz", ".fit.gz", *_VOTABLE_INPUT_SUFFIXES, ".avro",
    )
    with zipfile.ZipFile(src, "r") as zf:
        filenames = set(zf.namelist())
        members = sorted(
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith(supported)
            and not info.filename.lower().endswith(("_metadata.csv", "_sampling.csv"))
        )
        if not members:
            label = "<bytes>" if isinstance(path, (bytes, bytearray, memoryview)) else repr(path)
            raise ValueError(f"No supported XP files found in zip archive {label}")
        for member in members:
            raw = zf.read(member)
            low = member.lower()
            if low.endswith(_PARQUET_INPUT_SUFFIXES):
                batches.append(read_parquet(raw))
            elif low.endswith(".avro"):
                batches.append(read_avro(raw))
            elif low.endswith((".fits", ".fit", ".fits.gz", ".fit.gz")):
                suffix = ".fits.gz" if low.endswith(".gz") else ".fits"
                with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                    tmp.write(raw)
                    tmp.flush()
                    batches.append(read_fits(tmp.name))
            elif low.endswith(_VOTABLE_INPUT_SUFFIXES):
                batches.append(read_votable(raw))
            else:
                batch = read_xp_continuous(raw, corr_dtype=corr_dtype)
                companion = _csv_metadata_path(Path(member)).as_posix()
                if low.endswith((".csv", ".csv.gz")) and companion in filenames:
                    with io.TextIOWrapper(zf.open(companion), encoding="utf-8", newline="") as stream:
                        _restore_metadata(batch, _read_csv_metadata(stream))
                batches.append(batch)
    return concat_batches(batches)


def read_xp(path: str | Path) -> XPBatch:
    """Read Parquet, CSV/ECSV(.gz), FITS, VOTable, Avro or ZIP XP files, including HDFS."""
    s = str(path)
    if s.startswith("hdfs://"):
        from pyarrow import fs as pafs

        filesystem, fpath = pafs.FileSystem.from_uri(s)
        with filesystem.open_input_file(fpath) as handle:
            raw = handle.readall()
        low = fpath.lower()
        if low.endswith(".zip"):
            return read_zip(raw)
        if low.endswith(_PARQUET_INPUT_SUFFIXES):
            return read_parquet(raw)
        if low.endswith(".avro"):
            return read_avro(raw)
        if low.endswith(_VOTABLE_INPUT_SUFFIXES):
            return read_votable(raw)
        if low.endswith((".fits", ".fit", ".fits.gz", ".fit.gz")):
            with tempfile.NamedTemporaryFile(suffix=".fits.gz" if low.endswith(".gz") else ".fits") as tmp:
                tmp.write(raw)
                tmp.flush()
                return read_fits(tmp.name)
        return read_xp_continuous(raw)

    p = Path(path)
    name = p.name.lower()
    if name.endswith(".zip"):
        return read_zip(p)
    if name.endswith(_PARQUET_INPUT_SUFFIXES):
        return read_parquet(p)
    if name.endswith(".avro"):
        return read_avro(p)
    if name.endswith((".fits", ".fits.gz", ".fit", ".fit.gz")):
        return read_fits(p)
    if name.endswith(_VOTABLE_INPUT_SUFFIXES):
        return read_votable(p)
    return read_xp_continuous(p)


def write_ecsv_like(batch: XPBatch, path: str | Path) -> None:
    """Write a file in the archive's bulk layout (tests and fixtures)."""
    buffer = io.StringIO()
    buffer.write("# %ECSV 1.0\n# ---\n# fixture written by torchgaiaxp\n")
    if batch.release is not None:
        buffer.write(f"# data_release: {batch.release.upper()}\n")
    if batch.input_corrected:
        buffer.write(f"# {_INPUT_CORRECTED}: true\n")
    cols = ["source_id"]
    if batch.solution_id is not None:
        cols.append("solution_id")
    for b in BANDS:
        if batch.basis_function_id is not None:
            cols.append(f"{b}_basis_function_id")
        if batch.n_parameters is not None:
            cols.append(f"{b}_n_parameters")
        cols += [
            f"{b}_standard_deviation",
            f"{b}_n_relevant_bases",
            f"{b}_coefficients",
            f"{b}_coefficient_errors",
            f"{b}_coefficient_correlations",
        ]
    buffer.write(",".join(cols) + "\n")

    def arr(values) -> str:
        if values.size == 0 or not np.all(np.isfinite(values)):
            return ""
        return '"[' + ", ".join(repr(float(v)) for v in values) + ']"'

    for i in range(len(batch)):
        row = [str(int(batch.source_id[i]))]
        if batch.solution_id is not None:
            row.append(str(int(batch.solution_id[i])))
        for k in range(2):
            width = batch.coefficients.shape[-1]
            present = bool(width > 0 and np.all(np.isfinite(batch.coefficients[i, k])))
            if batch.basis_function_id is not None:
                row.append(str(int(batch.basis_function_id[i, k])) if present else "")
            if batch.n_parameters is not None:
                row.append(str(int(batch.n_parameters[i, k])) if present else "")
                width = int(batch.n_parameters[i, k]) or width
            n_corr = width * (width - 1) // 2
            row += [
                repr(float(batch.standard_deviation[i, k])) if (present and batch.standard_deviation is not None) else "",
                str(int(batch.n_relevant[i, k])) if (present and batch.n_relevant is not None) else "",
                arr(batch.coefficients[i, k, :width]),
                arr(batch.errors[i, k, :width]) if batch.errors is not None else "",
                arr(batch.correlations[i, k, :n_corr]) if batch.correlations is not None else "",
            ]
        buffer.write(",".join(row) + "\n")
    data = buffer.getvalue().encode()
    path = Path(path)
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "wb") as handle:
            handle.write(data)
    else:
        path.write_bytes(data)
