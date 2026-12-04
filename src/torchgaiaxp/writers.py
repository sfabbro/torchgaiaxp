"""Multi-format output writers (CSV, ECSV, FITS via torchfits, Parquet, VOTable, Avro)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .io import (
    _FITS_CORRECTED,
    _INPUT_CORRECTED,
    _KNOWN_ARRAY_COLUMNS,
    _csv_metadata_path,
    _is_corrected,
    _is_missing_scalar,
    write_fits,
    write_votable,
)

_PARQUET_CHUNK_ROWS = 4096

_SUPPORTED_FORMATS = {
    "csv": "csv",
    "ecsv": "ecsv",
    "fits": "fits",
    "fit": "fits",
    "parquet": "parquet",
    "pq": "parquet",
    "votable": "votable",
    "vot": "votable",
    "xml": "votable",
    "avro": "avro",
}

_EXTENSIONS = {
    "csv": ".csv",
    "ecsv": ".ecsv",
    "fits": ".fits",
    "parquet": ".parquet",
    "votable": ".xml",
    "avro": ".avro",
}


def standardise_output_format(fmt: str | None, *, default: str = "ecsv") -> str:
    """Normalize a GaiaXPy output format string or extension."""
    key = default if fmt is None else str(fmt).strip().lstrip(".").lower()
    if key not in _SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported output format {fmt!r}; supported: {sorted(set(_SUPPORTED_FORMATS.values()))}"
        )
    return _SUPPORTED_FORMATS[key]


def _check_overwrite(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists and overwrite=False: {path}")


def _is_array_cell(val) -> bool:
    return isinstance(val, (np.ndarray, list, tuple))


def _format_cell_csv(val, *, missing_array_value: str) -> str:
    if _is_missing_scalar(val):
        return ""
    if _is_array_cell(val):
        flat = np.asarray(val).reshape(-1)
        values = (repr(float(x)) if np.isfinite(x) else missing_array_value for x in flat)
        return '"[' + ", ".join(values) + ']"'
    if isinstance(val, (bool, np.bool_)):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return repr(float(val)) if np.isfinite(val) else ""
    s = str(val)
    if "," in s or '"' in s or "\n" in s:
        return '"' + s.replace('"', '""') + '"'
    return s


def _ecsv_datatype(series) -> tuple[str, str | None]:
    sample = next((v for v in series if not _is_missing_scalar(v)), None)
    if _is_array_cell(sample) or (
        sample is None and str(getattr(series, "name", "")).lower() in _KNOWN_ARRAY_COLUMNS
    ):
        return "string", "json"
    dt = np.asarray(series).dtype
    if dt.kind in ("i", "u"):
        return "int64", None
    if dt.kind == "b":
        return "bool", None
    if dt.kind == "f":
        return "float64", None
    return "string", None


def _write_csv_or_ecsv(
    df,
    path: Path,
    *,
    is_ecsv: bool,
    metadata: dict | None = None,
) -> Path:
    lines: list[str] = []
    if is_ecsv:
        lines.append("# %ECSV 1.0")
        lines.append("# ---")
        lines.append("# datatype:")
        for col in df.columns:
            dtype_name, subtype = _ecsv_datatype(df[col])
            lines.append(f"# - {{name: {col}, datatype: {dtype_name}}}" if subtype is None else f"# - {{name: {col}, datatype: {dtype_name}, subtype: {subtype}}}")
        meta = dict(getattr(df, "attrs", {}))
        if metadata:
            meta.update(metadata)
        if meta:
            lines.append("# meta:")
            for mk, mv in meta.items():
                lines.append(f"#   {mk}: {json.dumps(mv, default=lambda o: np.asarray(o).tolist())}")
        lines.append("# delimiter: ','")
    lines.append(",".join(str(c) for c in df.columns))
    missing_array_value = "null" if is_ecsv else "nan"
    with path.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
        for row in df.itertuples(index=False, name=None):
            cells = (_format_cell_csv(value, missing_array_value=missing_array_value) for value in row)
            stream.write(",".join(cells) + "\n")
    return path


def _chunk_to_list_array(values) -> pa.ListArray:
    n = len(values)
    offsets = np.empty(n + 1, dtype=np.int32)
    offsets[0] = 0
    parts: list[np.ndarray] = []
    null_mask = np.zeros(n, dtype=np.bool_)
    pos = 0
    for i, v in enumerate(values):
        if _is_missing_scalar(v):
            null_mask[i] = True
        else:
            arr = np.asarray(v, dtype=np.float64).reshape(-1)
            parts.append(arr)
            pos += arr.size
        offsets[i + 1] = pos
    flat = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    mask = pa.array(null_mask) if null_mask.any() else None
    return pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()),
        pa.array(flat, type=pa.float64()),
        mask=mask,
    )


def _write_parquet_output(df, path: Path, *, metadata: dict | None = None) -> Path:
    array_cols: set = set()
    scalar_arrays: dict = {}
    fields: list[pa.Field] = []
    for c in df.columns:
        series = df[c]
        sample = next((v for v in series if not _is_missing_scalar(v)), None)
        if _is_array_cell(sample) or (
            sample is None and str(c).lower() in _KNOWN_ARRAY_COLUMNS
        ):
            array_cols.add(c)
            fields.append(pa.field(str(c), pa.list_(pa.float64())))
        else:
            arr = pa.array(series)
            scalar_arrays[c] = arr
            fields.append(pa.field(str(c), arr.type))

    meta_dict = dict(getattr(df, "attrs", {}))
    if metadata:
        meta_dict.update(metadata)
    table_meta = None
    if meta_dict:
        table_meta = {
            "gaiaxpy_metadata": json.dumps(meta_dict, default=lambda o: np.asarray(o).tolist()),
        }
        if "sampling" in meta_dict:
            table_meta["positions"] = json.dumps(meta_dict["sampling"])
    schema = pa.schema(fields, metadata=table_meta)

    n_rows = len(df)
    if n_rows == 0:
        empty_cols = [
            pa.array([], type=pa.list_(pa.float64())) if c in array_cols else scalar_arrays[c]
            for c in df.columns
        ]
        pq.write_table(pa.Table.from_arrays(empty_cols, schema=schema), path, compression="zstd")
        return path

    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for start in range(0, n_rows, _PARQUET_CHUNK_ROWS):
            stop = min(start + _PARQUET_CHUNK_ROWS, n_rows)
            chunk_cols = [
                _chunk_to_list_array(df[c].iloc[start:stop])
                if c in array_cols
                else scalar_arrays[c].slice(start, stop - start)
                for c in df.columns
            ]
            writer.write_table(pa.Table.from_arrays(chunk_cols, schema=schema))
    return path


def _write_avro_output(df, path: Path, *, metadata: dict | None = None) -> Path:
    import pandas as pd

    try:
        import fastavro
    except ImportError as exc:
        raise ImportError("fastavro is required for output_format='avro': pip install fastavro") from exc
    def is_missing(value):
        return value is None or value is pd.NA or value is pd.NaT or (
            isinstance(value, (float, np.floating)) and math.isnan(value)
        )

    fields = []
    names = list(map(str, df.columns))
    for c, column in zip(names, df.columns):
        series = df[column]
        sample = next((v for v in series if not is_missing(v)), None)
        if isinstance(sample, (bool, np.bool_)) or series.dtype.kind == "b" or "_within_range_" in c:
            ftype: object = ["null", "boolean"]
        elif c == "source_id" or isinstance(sample, (int, np.integer)):
            ftype = ["null", "long"]
        elif _is_array_cell(sample):
            ftype = ["null", {"type": "array", "items": "double"}]
        elif isinstance(sample, (float, np.floating)):
            ftype = ["null", "double"]
        else:
            ftype = ["null", "string"]
        fields.append({"name": str(c), "type": ftype})
    schema = {"type": "record", "name": "GaiaXPOutput", "fields": fields}

    def records():
        for row in df.itertuples(index=False, name=None):
            rec = {}
            for c, v in zip(names, row):
                if is_missing(v):
                    rec[c] = None
                elif isinstance(v, (bool, np.bool_)):
                    rec[c] = bool(v)
                elif _is_array_cell(v):
                    rec[c] = [float(x) for x in np.asarray(v).reshape(-1)]
                elif isinstance(v, np.integer) or (c == "source_id" and isinstance(v, (int, float))):
                    rec[c] = int(v)
                elif isinstance(v, np.floating):
                    rec[c] = float(v)
                else:
                    rec[c] = v
            yield rec

    meta = {k: json.dumps(v, default=lambda o: np.asarray(o).tolist()) for k, v in (metadata or {}).items()}
    with open(path, "wb") as handle:
        fastavro.writer(handle, schema, records(), metadata=meta or None)
    return path


def write_output(
    df,
    output_path: str | Path = ".",
    output_file: str = "output_spectra",
    output_format: str | None = None,
    *,
    sampling=None,
    metadata: dict | None = None,
    overwrite: bool = True,
) -> Path:
    """Write GaiaXPy-style tables and preserve mean-spectrum correction metadata.

    CSV stores release and correction state in ``<stem>_metadata.csv``. FITS
    stores the correction flag as ``GXPCORR``. Other formats embed the
    ``torchgaiaxp.input_corrected`` metadata key.
    """
    fmt = standardise_output_format(output_format, default="ecsv")
    ext = _EXTENSIONS[fmt]
    out_dir = Path(output_path)
    rel_file = Path(output_file)
    base = rel_file if rel_file.is_absolute() else out_dir / rel_file
    target = base if base.name.lower().endswith(ext) else base.with_name(f"{base.name}{ext}")
    _check_overwrite(target, overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(getattr(df, "attrs", {}))
    if metadata:
        meta.update(metadata)
    if sampling is not None:
        meta["sampling"] = np.asarray(sampling).tolist()

    sampling_values = meta.get("sampling")
    if fmt == "csv":
        metadata_target = _csv_metadata_path(target)
        rows = []
        if "data_release" in meta:
            rows.append(("data_release", str(meta["data_release"]), "string"))
        if _INPUT_CORRECTED in meta:
            rows.append((_INPUT_CORRECTED, json.dumps(_is_corrected(meta[_INPUT_CORRECTED])), "boolean"))
        write_metadata = bool(rows) or metadata_target.exists()
        if write_metadata:
            _check_overwrite(metadata_target, overwrite)
        if sampling_values is not None:
            sampling_target = target.with_name(f"{target.stem}_sampling.csv")
            _check_overwrite(sampling_target, overwrite)
        _write_csv_or_ecsv(df, target, is_ecsv=False)
        if write_metadata:
            with metadata_target.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["field", "value", "type"])
                writer.writerows(rows)
        if sampling_values is not None:
            with sampling_target.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["pos"])
                writer.writerow([str(tuple(np.atleast_1d(sampling_values).tolist()))])
        return target
    if fmt == "ecsv":
        return _write_csv_or_ecsv(df, target, is_ecsv=True, metadata=meta)
    if fmt == "parquet":
        return _write_parquet_output(df, target, metadata=meta)
    if fmt == "fits":
        hdr = {}
        if "data_type" in meta:
            hdr["DATATYPE"] = str(meta["data_type"])
        if "data_release" in meta:
            hdr["RELEASE"] = str(meta["data_release"])
        if _INPUT_CORRECTED in meta:
            hdr[_FITS_CORRECTED] = _is_corrected(meta[_INPUT_CORRECTED])
        if sampling_values is not None:
            hdr["SAMPLING"] = str(tuple(np.atleast_1d(sampling_values).tolist()))
        return write_fits(df, target, header=hdr or None, overwrite=overwrite)
    if fmt == "votable":
        params = {k: json.dumps(v, default=lambda o: np.asarray(o).tolist()) for k, v in meta.items()}
        return write_votable(df, target, params=params, overwrite=overwrite)
    return _write_avro_output(df, target, metadata=meta)
