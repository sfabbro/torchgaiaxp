"""Regression coverage for DR4 input state, release evidence, API, I/O, writers, and plotting."""

from __future__ import annotations

import builtins
import gzip
import io
import urllib.error
import warnings
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from torchgaiaxp import (
    XPSpectra,
    get_required_columns,
    inverse_covariance,
    inverse_square_root_covariance,
    plot_spectra,
)
from torchgaiaxp._assets import _EXTRA_RELEASES, parse_release, register_release, resolve_release
from torchgaiaxp.api import _load_xp_spectra
from torchgaiaxp.archive import GaiaArchiveClient
from torchgaiaxp.io import (
    XPBatch,
    _arrow_list_to_numpy,
    _compact_pa_table_to_batch,
    _df_array_col,
    _tabular_to_columns,
    concat_batches,
    from_dataframe,
    read_avro,
    read_fits,
    read_parquet,
    read_votable,
    read_xp,
    read_xp_continuous,
    read_zip,
    to_dataframe,
    to_parquet,
    write_ecsv_like,
    write_fits,
    write_votable,
)
from torchgaiaxp.writers import _ecsv_datatype, write_output

DR3_ID = 4545469030156206080
DR4_ID = 4545785689505005568


@pytest.fixture
def dr4_batch():
    n = 55
    coefficients = np.zeros((1, 2, n))
    coefficients[0, :, 0] = [100, 120]
    errors = np.full_like(coefficients, 0.05)
    errors[:, 0, 51:] = 0
    return XPBatch(
        source_id=np.array([2**60 + 7]),
        coefficients=coefficients,
        errors=errors,
        correlations=np.zeros((1, 2, n * (n - 1) // 2)),
        standard_deviation=np.ones((1, 2)),
        n_relevant=np.array([[31, 45]], dtype=np.int16),
        solution_id=np.array([DR4_ID]),
        basis_function_id=np.array([[0, 0]]),
        n_parameters=np.array([[51, 55]]),
        release="dr4",
    )


@pytest.mark.parametrize("format", ["csv", "ecsv", "fits", "parquet", "votable", "avro"])
def test_corrected_dr4_roundtrip_calibration(dr4_batch, tmp_path, format):
    xp = XPSpectra.from_batch(dr4_batch).corrected()
    output = write_output(to_dataframe(xp), tmp_path, "corrected", format)
    restored = read_xp(output)
    assert restored.release == "dr4"
    assert restored.input_corrected
    expected = xp.calibrate()
    actual = XPSpectra.from_batch(restored).calibrate()
    torch.testing.assert_close(actual["flux"], expected["flux"], rtol=1e-12, atol=0)
    torch.testing.assert_close(actual["flux_error"], expected["flux_error"], rtol=1e-12, atol=0)
    if format == "csv":
        path = tmp_path / "csv.zip"
        with zipfile.ZipFile(path, "w") as bundle:
            bundle.write(output, "nested/corrected.csv")
            bundle.write(tmp_path / "corrected_metadata.csv", "nested/corrected_metadata.csv")
        assert read_xp(path).input_corrected
        write_output(to_dataframe(dr4_batch), tmp_path, "corrected", format)
        assert not read_xp(output).input_corrected


def test_known_release_evidence_with_unknown_solution_ids():
    assert resolve_release(solution_id=[DR4_ID, 123]) == "dr4"
    with pytest.raises(ValueError, match="Supply release explicitly"):
        resolve_release(solution_id=[123])
    assert resolve_release(solution_id=[123], n_parameters=[[51, 55]]) == "dr4"
    assert resolve_release(solution_id=[123], release="DR4") == "dr4"
    with pytest.raises(ValueError, match="mixes solution_ids"):
        resolve_release(solution_id=[DR3_ID, DR4_ID, 123])
    with pytest.raises(ValueError, match="n_parameters.*conflicts"):
        resolve_release(solution_id=[DR4_ID, 123], n_parameters=[[55, 55]])
    with pytest.raises(ValueError, match="solution_id.*conflicts"):
        resolve_release(solution_id=[DR4_ID, 123], release="dr3")
    with pytest.raises(ValueError, match="incompatible Gaia release n_parameters"):
        resolve_release(n_parameters=[[51, 55], [55, 55]])


def test_zip_and_concat_reject_mixed_releases(dr4_batch, tmp_path):
    dr3 = replace(
        dr4_batch,
        release="Gaia DR3",
        n_parameters=np.array([[55, 55]]),
        solution_id=np.array([DR3_ID]),
    )
    with pytest.raises(ValueError, match="mixed Gaia releases"):
        concat_batches([dr3, dr4_batch])
    with pytest.raises(ValueError, match="mixes solution_ids"):
        concat_batches([replace(dr3, release=None), replace(dr4_batch, release=None)])
    with pytest.raises(ValueError, match="incompatible Gaia release n_parameters"):
        concat_batches([
            replace(dr3, release=None, solution_id=None),
            replace(dr4_batch, release=None, solution_id=None),
        ])
    first = to_parquet(dr3, tmp_path / "dr3.parquet")
    second = to_parquet(dr4_batch, tmp_path / "dr4.parquet")
    path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.write(first, first.name)
        bundle.write(second, second.name)
    with pytest.raises(ValueError, match="mixed Gaia releases"):
        read_xp(path)


def test_zip_preserves_optional_fields_for_rows_with_data(dr4_batch, tmp_path):
    missing = XPBatch(np.array([8]), dr4_batch.coefficients, release=" GaIa DR4 ")
    first = to_parquet(dr4_batch, tmp_path / "a.parquet", float_dtype=np.float64)
    second = to_parquet(missing, tmp_path / "b.parquet")
    path = tmp_path / "mixed-schema.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.write(first, first.name)
        bundle.write(second, second.name)
    result = read_xp(path)
    np.testing.assert_array_equal(result.source_id, [2**60 + 7, 8])
    for name in ("errors", "correlations", "standard_deviation"):
        np.testing.assert_array_equal(getattr(result, name)[:1], getattr(dr4_batch, name))
        assert np.isnan(getattr(result, name)[1]).all()
    np.testing.assert_array_equal(result.solution_id, [DR4_ID, -1])
    np.testing.assert_array_equal(result.basis_function_id, [[0, 0], [-1, -1]])
    np.testing.assert_array_equal(result.n_parameters, [[51, 55], [0, 0]])
    np.testing.assert_array_equal(result.n_relevant, [[31, 45], [0, 0]])


def test_compact_parquet_parent_nulls_on_sliced_arrays():
    def fixed(width, value, *, dtype=None):
        return pa.array(
            [[0] * width, None, [value] * width], type=pa.list_(dtype or pa.float64(), width)
        )

    table = pa.table({
        "source_id": [5, 6, 7],
        "coefficients": fixed(110, 2),
        "errors": fixed(110, 3),
        "correlations": fixed(2970, 4, dtype=pa.float32()),
        "basis_function_id": fixed(2, 0, dtype=pa.int64()),
        "n_parameters": fixed(2, 55, dtype=pa.int16()),
    }).slice(1, 2)
    batch = _compact_pa_table_to_batch(table)
    np.testing.assert_array_equal(batch.source_id, [6, 7])
    for name, value in (("coefficients", 2), ("errors", 3), ("correlations", 4)):
        assert np.isnan(getattr(batch, name)[0]).all()
        assert (getattr(batch, name)[1] == value).all()
    np.testing.assert_array_equal(batch.basis_function_id, [[-1, -1], [0, 0]])
    np.testing.assert_array_equal(batch.n_parameters, [[0, 0], [55, 55]])


def test_avro_boolean_and_nullable_boolean(tmp_path):
    from fastavro import reader

    df = pd.DataFrame({"flag": [True, False], "nullable": pd.array([False, None], dtype="boolean")})
    path = write_output(df, tmp_path, "booleans", "avro")
    with path.open("rb") as stream:
        rows = reader(stream)
        assert [f["type"] for f in rows.writer_schema["fields"]] == [["null", "boolean"]] * 2
        assert list(rows) == [{"flag": True, "nullable": False}, {"flag": False, "nullable": None}]


def test_flat_avro_preserves_ids_and_metadata_across_chunks(dr4_batch, tmp_path, monkeypatch):
    import torchgaiaxp.io as xp_io

    monkeypatch.setattr(xp_io, "_AVRO_CHUNK_ROWS", 1)
    single = to_dataframe(replace(dr4_batch, input_corrected=True))
    frame = pd.concat([single, single], ignore_index=True)
    source_ids = [2**60 + 3, 2**60 + 1]
    frame["source_id"] = source_ids
    frame.at[1, "bp_coefficients"] = None
    frame.at[1, "bp_coefficient_errors"] = None
    frame.at[1, "bp_coefficient_correlations"] = None
    frame.at[1, "bp_n_parameters"] = 0
    path = write_output(frame, tmp_path, "mean", "avro")
    batch = read_xp(path)
    assert batch.input_corrected and batch.release == "dr4"
    np.testing.assert_array_equal(batch.source_id, source_ids)
    assert np.isnan(batch.coefficients[1, 0]).all()
    np.testing.assert_array_equal(batch.coefficients[1, 1], dr4_batch.coefficients[0, 1])


@pytest.mark.parametrize("format", ["csv", "ecsv", "fits", "parquet", "votable", "avro"])
def test_archive_adql_propagates_format(dr4_batch, tmp_path, monkeypatch, format):
    frame = to_dataframe(dr4_batch)
    path = write_output(frame, tmp_path, "result", format)
    client = GaiaArchiveClient()

    def request(url, *, data):
        assert url.endswith("/tap/sync")
        assert data["FORMAT"] == format
        return path.read_bytes(), "application/octet-stream"

    monkeypatch.setattr(client, "_request", request)
    batch = client.fetch_adql("select * from gaiadr4.xp_continuous_mean_spectrum", format=format)
    np.testing.assert_array_equal(batch.coefficients, dr4_batch.coefficients)


def test_archive_id_only_results_explicitly_require_csv(tmp_path, monkeypatch):
    path = tmp_path / "ids.parquet"
    pq.write_table(pa.table({"source_id": [42]}), path)
    client = GaiaArchiveClient()
    monkeypatch.setattr(
        client, "_request", lambda url, data: (path.read_bytes(), "application/parquet")
    )
    with pytest.raises(ValueError, match="source-ID-only results require format='csv'"):
        client.fetch_adql("select source_id from gaiadr4.gaia_source", format="parquet")


def test_compressed_output_names_and_empty_schema(dr4_batch, tmp_path):
    path = tmp_path / "wrong.PARQUET.GZ"
    with pytest.raises(ValueError, match="use a .parquet suffix"):
        to_parquet(dr4_batch, path)
    assert not path.exists()
    for suffix, writer in (("ECSV.GZ", write_ecsv_like), ("VOT.GZ", write_votable)):
        output = tmp_path / f"compressed.{suffix}"
        writer(dr4_batch, output)
        assert gzip.decompress(output.read_bytes())
        np.testing.assert_array_equal(read_xp(output).source_id, dr4_batch.source_id)

    frame = to_dataframe(XPSpectra.from_batch(dr4_batch)[:0])
    assert list(frame.columns) == list(to_dataframe(dr4_batch).columns)
    output = write_output(frame, tmp_path, "empty", "avro")
    batch = read_xp(output)
    assert len(batch) == 0
    assert batch.release == "dr4"
    assert batch.errors is not None and batch.correlations is not None


def test_astropy_fits_fallback_rejects_filters(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torchfits", None)
    with pytest.raises(NotImplementedError, match="columns and where require"):
        read_fits("unused.fits", where="source_id = 1")
    with pytest.raises(NotImplementedError, match="columns and where require"):
        read_fits("unused.fits", columns=["source_id"])


def _single_band_df() -> pd.DataFrame:
    bp = np.linspace(1.0, 2.0, 55)
    bp_err = np.full(55, 0.05)
    bp_corr = np.zeros(55 * 54 // 2)
    df = pd.DataFrame({
        "source_id": [101, 102],
        "bp_coefficients": [bp, bp * 2.0],
        "rp_coefficients": [None, np.nan],
        "bp_coefficient_errors": [bp_err, bp_err],
        "rp_coefficient_errors": [None, None],
        "bp_coefficient_correlations": [bp_corr, bp_corr],
        "rp_coefficient_correlations": [None, None],
        "bp_standard_deviation": [1.0, 1.0],
        "rp_standard_deviation": [np.nan, np.nan],
        "bp_n_parameters": [55, 55],
        "rp_n_parameters": [0, 0],
    })
    df.attrs["data_release"] = "Gaia DR3"
    return df


def test_parquet_and_fits_single_band_and_empty_schema(tmp_path, monkeypatch):
    import torchgaiaxp.writers as writers_mod

    df = _single_band_df()
    monkeypatch.setattr(writers_mod, "_PARQUET_CHUNK_ROWS", 1)
    pq_path = write_output(df, tmp_path, output_file="single_band", output_format="parquet")
    schema = pq.read_schema(pq_path)
    assert schema.field("rp_coefficients").type == pa.list_(pa.float64())
    assert schema.field("rp_coefficient_errors").type == pa.list_(pa.float64())
    batch = read_xp(pq_path)
    assert len(batch) == 2
    assert np.isfinite(batch.coefficients[:, 0]).all()
    assert np.isnan(batch.coefficients[:, 1]).all()

    fits_path = write_output(df, tmp_path, output_file="single_band", output_format="fits")
    fits_batch = read_xp(fits_path)
    assert len(fits_batch) == 2
    assert np.isnan(fits_batch.coefficients[:, 1]).all()

    empty = df.iloc[:0]
    empty_pq = write_output(empty, tmp_path, output_file="empty_xp", output_format="parquet")
    empty_schema = pq.read_schema(empty_pq)
    assert empty_schema.field("bp_coefficients").type == pa.list_(pa.float64())
    assert empty_schema.field("rp_coefficients").type == pa.list_(pa.float64())
    cols = _tabular_to_columns(empty)
    assert isinstance(cols["bp_coefficients"], pa.Array)
    assert cols["bp_coefficients"].type == pa.list_(pa.float64())
    assert _ecsv_datatype(empty["bp_coefficients"]) == ("string", "json")


def test_write_fits_astropy_fallback_with_missing_bands(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def block_torchfits(name, *args, **kwargs):
        if name == "torchfits":
            raise ImportError("torchfits disabled for fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torchfits)
    df = _single_band_df()
    df.at[1, "bp_coefficients"] = None
    path = write_fits(df, tmp_path / "fallback.fits")
    batch = read_fits(path)
    assert np.isfinite(batch.coefficients[0, 0]).all()
    assert np.isnan(batch.coefficients[1, 0]).all()
    assert np.isnan(batch.coefficients[:, 1]).all()


def test_mismatched_array_row_widths_raise_value_error(tmp_path):
    arr = pa.array([[1.0, 2.0], None, [], [3.0, 4.0, 5.0]], type=pa.list_(pa.float64()))
    with pytest.raises(ValueError, match="row 3 has 3 values, expected 2"):
        _arrow_list_to_numpy(arr)

    ok_arr = pa.array([[1.0, 2.0], None, [], [3.0, 4.0]], type=pa.list_(pa.float64()))
    out = _arrow_list_to_numpy(ok_arr)
    assert np.isnan(out[1]).all() and np.isnan(out[2]).all()
    np.testing.assert_array_equal(out[0], [1.0, 2.0])

    series = pd.Series([[1.0, 2.0], [], None, [3.0]], dtype=object)
    with pytest.raises(ValueError, match="row 3 has 1 values, expected 2"):
        _df_array_col(series)

    vot_xml = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        b'<RESOURCE><TABLE>'
        b'<FIELD name="source_id" datatype="long"/>'
        b'<FIELD name="bp_coefficients" datatype="double" arraysize="*"/>'
        b'<DATA><TABLEDATA>'
        b'<TR><TD>1</TD><TD>1.0 2.0</TD></TR>'
        b'<TR><TD>2</TD><TD></TD></TR>'
        b'<TR><TD>3</TD><TD>3.0 4.0 5.0</TD></TR>'
        b'</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'
    )
    with pytest.raises(ValueError, match="row 2 has 3 values, expected 2"):
        read_votable(vot_xml)


def test_get_required_columns_torchgaiaxp_names():
    for fn in (
        "inverse_covariance",
        "inverse_square_root_covariance",
        inverse_covariance,
        inverse_square_root_covariance,
    ):
        req = get_required_columns(fn)
        assert "bp_coefficients" in req.required
        assert "bp_coefficient_correlations" in req.required


def test_register_release_normalizes_prefix(tmp_path):
    (tmp_path / "instrument.json").write_text('{"n_bases": {"bp": 55, "rp": 55}}', encoding="utf-8")
    try:
        register_release("  Gaia DR99  ", tmp_path)
        assert parse_release("Gaia DR99") == "dr99"
        assert parse_release("dr99") == "dr99"
    finally:
        _EXTRA_RELEASES.pop("dr99", None)


def test_load_xp_spectra_preserves_series_attrs():
    bp = np.linspace(1.0, 2.0, 51)
    rp = np.linspace(1.0, 2.0, 55)
    row = pd.Series({
        "source_id": 42,
        "bp_coefficients": bp,
        "rp_coefficients": rp,
        "bp_n_parameters": 51,
        "rp_n_parameters": 55,
    })
    row.attrs["data_release"] = "Gaia DR4"
    row.attrs["torchgaiaxp.input_corrected"] = True
    xp = _load_xp_spectra(row)
    assert xp.release == "dr4"
    assert xp.input_corrected is True


def test_archive_fetch_adql_propagates_release_and_closes_http_error(tmp_path, monkeypatch):
    client = GaiaArchiveClient()
    csv_payload = (
        "source_id,bp_n_parameters,bp_coefficients,bp_standard_deviation,"
        "rp_n_parameters,rp_coefficients,rp_standard_deviation\n"
        '1,51,"[' + ", ".join(["1.0"] * 51) + ']",1.0,'
        '55,"[' + ", ".join(["1.0"] * 55) + ']",1.0\n'
    ).encode("utf-8")
    monkeypatch.setattr(
        client, "_query_payload", lambda q, *, format="csv": (csv_payload, "text/csv")
    )
    batch = client.fetch_adql("SELECT * FROM gaiadr4.xp_continuous_mean_spectrum", release="dr4")
    assert batch.release == "dr4"

    closed = {"flag": False}

    class DummyStream(io.BytesIO):
        def close(self):
            closed["flag"] = True
            super().close()

    err = urllib.error.HTTPError(
        "https://example.test/tap", 500, "Server Error", {}, DummyStream(b"boom")
    )

    class DummyOpener:
        def open(self, req, timeout=None):
            raise err

    client._opener = DummyOpener()
    with pytest.raises(RuntimeError, match="HTTP 500.*boom"):
        client._request("https://example.test/tap")
    assert closed["flag"] is True


def test_missing_value_checks_float32_nan_and_pandas_na(tmp_path):
    series = pd.Series(
        [np.float32(np.nan), pd.NA, pd.NaT, np.array([1.0, 2.0])],
        dtype=object,
        name="bp_coefficients",
    )
    arr = _df_array_col(series)
    assert arr.shape == (4, 2)
    assert np.isnan(arr[:3]).all()
    np.testing.assert_array_equal(arr[3], [1.0, 2.0])

    assert _ecsv_datatype(series) == ("string", "json")

    df = pd.DataFrame({"source_id": [1, 2, 3, 4], "bp_coefficients": series})
    cols = _tabular_to_columns(df)
    assert isinstance(cols["bp_coefficients"], pa.Array)
    assert cols["bp_coefficients"].null_count == 3

    pq_path = write_output(df, tmp_path, output_file="missing_scalars", output_format="parquet")
    back = read_parquet(pq_path)
    assert np.isnan(back.coefficients[:3, 0]).all()
    np.testing.assert_array_equal(back.coefficients[3, 0], [1.0, 2.0])


def test_zero_width_coefficients_not_marked_present(tmp_path):
    batch = XPBatch(
        source_id=np.array([1, 2], dtype=np.int64),
        coefficients=np.empty((2, 2, 0), dtype=np.float64),
    )
    df = to_dataframe(batch)
    assert df["bp_coefficients"].isna().all()
    assert df["rp_coefficients"].isna().all()

    ecsv_path = tmp_path / "zero_width.ecsv"
    write_ecsv_like(batch, ecsv_path)
    lines = [
        line for line in ecsv_path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    ]
    assert "[]" not in lines[1]


def test_write_votable_2d_integer_array_formatting(tmp_path):
    path = write_votable(
        {
            "source_id": np.array([1, 2], dtype=np.int64),
            "flags": np.array([[10, 20], [30, 40]], dtype=np.int64),
        },
        tmp_path / "ints.xml",
    )
    text = path.read_text(encoding="utf-8")
    assert "<TD>10 20</TD>" in text
    assert "<TD>30 40</TD>" in text
    assert "10.0" not in text


def test_read_zip_bytes_error_omits_raw_payload():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", b"hello")
    raw = buf.getvalue()
    with pytest.raises(ValueError) as exc_info:
        read_zip(raw)
    msg = str(exc_info.value)
    assert "<bytes>" in msg
    assert "PK" not in msg


def test_read_avro_accepts_bytearray_and_memoryview(tmp_path):
    df = _single_band_df()
    avro_path = write_output(df, tmp_path, output_file="sample", output_format="avro")
    raw = avro_path.read_bytes()
    b1 = read_avro(bytearray(raw))
    b2 = read_avro(memoryview(raw))
    np.testing.assert_array_equal(b1.source_id, [101, 102])
    np.testing.assert_array_equal(b2.source_id, [101, 102])


def test_basis_function_id_preserves_int64_precision(tmp_path):
    big_bp = (1 << 60) + 7
    big_rp = (1 << 60) + 13
    batch = XPBatch(
        source_id=np.array([1], dtype=np.int64),
        coefficients=np.ones((1, 2, 55), dtype=np.float64),
        basis_function_id=np.array([[big_bp, big_rp]], dtype=np.int64),
    )
    df = to_dataframe(batch)
    assert from_dataframe(df).basis_function_id.tolist() == [[big_bp, big_rp]]

    ecsv_path = tmp_path / "big_bf.ecsv"
    write_ecsv_like(batch, ecsv_path)
    assert read_xp_continuous(ecsv_path).basis_function_id.tolist() == [[big_bp, big_rp]]

    pq_path = write_output(df, tmp_path, output_file="big_bf", output_format="parquet")
    assert read_parquet(pq_path).basis_function_id.tolist() == [[big_bp, big_rp]]


def test_write_output_preserves_subdir_and_plotter_edge_cases(tmp_path):
    df = pd.DataFrame({"source_id": [1], "val": [2.5]})
    out = write_output(df, tmp_path, output_file="nested/sub/result", output_format="ecsv")
    assert out == tmp_path / "nested/sub/result.ecsv"
    assert out.is_file()

    scalar_spec = {
        "wavelength": np.array(500.0),
        "flux": np.array([1.25]),
        "flux_error": None,
    }
    figs = plot_spectra(
        scalar_spec,
        show_plot=False,
        output_path=tmp_path,
        output_file="plots/scalar.png",
        format="png",
    )
    assert len(figs) == 1
    assert (tmp_path / "plots/scalar.png").is_file()
    assert not (tmp_path / "plots/scalar.png.png").exists()

    two_spec = {
        "wavelength": np.array([400.0, 500.0]),
        "flux": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "flux_error": None,
    }
    plot_spectra(
        two_spec,
        multi=False,
        show_plot=False,
        output_path=tmp_path,
        output_file="plots/pair.png",
        format="png",
    )
    assert (tmp_path / "plots/pair_0.png").is_file()
    assert (tmp_path / "plots/pair_1.png").is_file()

    nan_spec = {
        "wavelength": np.array([400.0, 500.0]),
        "flux": np.array([[np.nan, np.nan]]),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot_spectra(nan_spec, multi=True, show_plot=False, legend=True)
    assert not any("No artists with labels found" in str(w.message) for w in caught)
