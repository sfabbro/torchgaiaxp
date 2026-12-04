"""Mean spectrum I/O for the released Gaia DR4 catalogue."""

from __future__ import annotations

import ast
import csv
import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from torchgaiaxp import XPSpectra, calibrate
from torchgaiaxp.archive import GaiaArchiveClient
from torchgaiaxp.io import (
    _arrow_list_to_numpy,
    from_dataframe,
    read_xp,
    to_dataframe,
    to_parquet,
    write_ecsv_like,
    write_fits,
    write_votable,
)
from torchgaiaxp.writers import write_output

DR4_IDS = [4545785689505005576, 4545785689505005577, 4545785689505005598]
SOURCE_IDS = [2**60 + 9, 2**60 + 4, 2**60 + 6]


def test_rp_only_dr4_with_nullable_solution_id():
    frame = pd.DataFrame({
        "source_id": SOURCE_IDS[:2],
        "solution_id": pd.array([DR4_IDS[0], None], dtype="Int64"),
        "rp_coefficients": [np.ones(55), np.ones(55)],
        "rp_n_parameters": [55, 55],
    })
    xp = XPSpectra.from_dataframe(frame)
    assert xp.release == "dr4"
    assert xp.solution_id.tolist() == [DR4_IDS[0], -1]


@pytest.fixture
def dr4_frame():
    data = {"source_id": SOURCE_IDS, "solution_id": pd.array(DR4_IDS, dtype="Int64")}
    for band, width, missing in (("bp", 51, 1), ("rp", 55, 2)):
        coefficients = np.linspace(1, 2, width)
        errors = np.linspace(0.02, 0.04, width)
        correlations = np.linspace(-0.01, 0.01, width * (width - 1) // 2)
        for name, values in (
            ("coefficients", coefficients),
            ("coefficient_errors", errors),
            ("coefficient_correlations", correlations),
            ("standard_deviation", 2.0),
            ("n_parameters", width),
            ("n_relevant_bases", width - 2),
            ("basis_function_id", 0),
        ):
            data[f"{band}_{name}"] = [None if i == missing else values for i in range(3)]
    frame = pd.DataFrame(data)
    frame.attrs["data_release"] = "Gaia DR4"
    return frame


@pytest.mark.parametrize("format", ["csv.gz", "fits", "vot", "voparquet", "parquet"])
def test_dr4_mean_catalogue_formats(dr4_frame, tmp_path, format):
    expected = from_dataframe(dr4_frame)
    path = tmp_path / f"catalogue.{format}"
    if format == "voparquet":
        pq.write_table(pa.Table.from_pandas(dr4_frame), path)
    else:
        writer = {
            "csv.gz": write_ecsv_like,
            "fits": write_fits,
            "vot": write_votable,
            "parquet": to_parquet,
        }[format]
        writer(expected, path)
    batch = read_xp(path)
    np.testing.assert_array_equal(batch.source_id, SOURCE_IDS)
    np.testing.assert_array_equal(batch.solution_id, DR4_IDS)
    np.testing.assert_array_equal(batch.n_parameters, [[51, 55], [0, 55], [51, 0]])
    np.testing.assert_allclose(batch.coefficients, expected.coefficients, equal_nan=True)
    np.testing.assert_allclose(batch.errors, expected.errors, equal_nan=True)
    np.testing.assert_allclose(batch.correlations, expected.correlations, rtol=1e-6, equal_nan=True)
    assert len(to_dataframe(batch)["bp_coefficients"].iloc[0]) == 51
    if format == "parquet":
        assert batch.release == "dr4"


def test_fixed_size_null_list_after_arrow_slice():
    values = pa.array([[1., 2.], [3., 4.], None, [5., 6.]], type=pa.list_(pa.float64(), 2))
    np.testing.assert_array_equal(
        _arrow_list_to_numpy(values.slice(1, 3)), [[3., 4.], [np.nan, np.nan], [5., 6.]],
    )


def test_read_gzip_parquet_direct_and_in_zip(dr4_frame, tmp_path):
    raw = tmp_path / "catalogue.parquet"
    pq.write_table(pa.Table.from_pandas(dr4_frame), raw)
    compressed = tmp_path / "catalogue.PARQUET.GZ"
    compressed.write_bytes(gzip.compress(raw.read_bytes()))
    archive = tmp_path / "catalogue.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(compressed, arcname=compressed.name)
    for path in (compressed, archive):
        batch = read_xp(path)
        np.testing.assert_array_equal(batch.solution_id, DR4_IDS)
        np.testing.assert_allclose(batch.coefficients, from_dataframe(dr4_frame).coefficients)


@pytest.mark.parametrize("format", ["csv", "ecsv", "fits", "parquet"])
def test_dr4_sampled_output_preserves_grid_and_missing_samples(dr4_frame, tmp_path, format):
    sampling = np.linspace(400, 900, 17)
    result, _ = calibrate(
        dr4_frame, sampling=sampling, output_path=tmp_path, output_file="calibrated",
        output_format=format, save_file=True,
    )
    assert np.isnan(result["flux"].iloc[2]).any()
    path = tmp_path / f"calibrated.{format}"
    if format == "csv":
        with (tmp_path / "calibrated_sampling.csv").open() as stream:
            restored = ast.literal_eval(next(csv.DictReader(stream))["pos"])
    elif format == "ecsv":
        from astropy.table import Table

        table = Table.read(path)
        restored = table.meta["sampling"]
        np.testing.assert_allclose(np.asarray(table["flux"][2], dtype=float), result["flux"].iloc[2])
    elif format == "fits":
        from astropy.io import fits

        restored = ast.literal_eval(fits.getheader(path, 1)["SAMPLING"])
    else:
        restored = json.loads(pq.read_schema(path).metadata[b"positions"])
    np.testing.assert_array_equal(restored, sampling)


def test_dr4_covariance_input_formats(dr4_frame):
    expected = from_dataframe(dr4_frame)
    cov_frame = dr4_frame.copy()
    for band, width, missing in (("bp", 51, 1), ("rp", 55, 2)):
        e = cov_frame.pop(f"{band}_coefficient_errors").iloc[0] / 2
        corr = cov_frame.pop(f"{band}_coefficient_correlations").iloc[0]
        rows, cols = np.tril_indices(width, -1)
        cov = np.diag(e**2)
        cov[rows, cols] = e[rows] * e[cols] * corr
        cov[cols, rows] = cov[rows, cols]
        if band == "bp":
            cov = cov[np.tril_indices(width)]
        cov_frame[f"{band}_coefficient_covariances"] = [None if i == missing else cov for i in range(3)]
    batch = from_dataframe(cov_frame)
    np.testing.assert_allclose(batch.errors, expected.errors, equal_nan=True)
    np.testing.assert_allclose(batch.correlations, expected.correlations, equal_nan=True)
    assert from_dataframe(to_dataframe(batch)).release == "dr4"


@pytest.mark.parametrize("band,width", [("bp", 51), ("rp", 55)])
def test_dr4_single_band_dataframe(dr4_frame, band, width):
    columns = ["source_id", *(c for c in dr4_frame if c.startswith(f"{band}_"))]
    batch = from_dataframe(dr4_frame.loc[[0], columns])
    xp = XPSpectra.from_batch(batch)
    k = 0 if band == "bp" else 1
    assert xp.release == "dr4"
    assert xp.coefficients.shape == (1, 2, 55)
    np.testing.assert_array_equal(xp.coefficients[0, k, :width].numpy(), dr4_frame[f"{band}_coefficients"].iloc[0])
    assert np.isnan(xp.coefficients[0, 1 - k].numpy()).all()
    assert np.isnan(xp.errors[0, 1 - k].numpy()).all()
    assert np.isnan(xp.correlations[0, 1 - k].numpy()).all()


@pytest.mark.parametrize("format", ["ecsv", "fits", "parquet", "votable", "avro"])
def test_dr4_rp_only_saved_output_preserves_release(dr4_frame, tmp_path, format):
    # The simulator emits selected-band widths and release metadata without a solution ID.
    columns = ["source_id", *(c for c in dr4_frame if c.startswith("rp_"))]
    frame = dr4_frame.loc[[0], columns]
    path = write_output(frame, tmp_path, output_file="simulated", output_format=format)
    xp = XPSpectra.from_batch(read_xp(path))
    assert xp.release == "dr4"
    np.testing.assert_array_equal(xp.source_id.numpy(), SOURCE_IDS[:1])
    np.testing.assert_array_equal(xp.coefficients[0, 1].numpy(), frame["rp_coefficients"].iloc[0])
    assert np.isnan(xp.coefficients[0, 0].numpy()).all()


def test_dr4_mean_avro(tmp_path, monkeypatch):
    from fastavro import writer

    import torchgaiaxp.io as xp_io

    # Exercise a chunk containing only BP followed by a chunk containing only RP.
    monkeypatch.setattr(xp_io, "_AVRO_CHUNK_ROWS", 1)
    solution = {
        "type": "record",
        "name": "Solution",
        "fields": [
            {"name": "numberOfParameters", "type": "int"},
            {"name": "standardDeviation", "type": "double"},
            {"name": "parameters", "type": {"type": "array", "items": "double"}},
            {"name": "covariance", "type": {"type": "array", "items": "double"}},
        ],
    }
    spec = {
        "type": "record",
        "name": "Spectrum",
        "fields": [
            {"name": "basisFunctionSetDefId", "type": "long"},
            {"name": "NRelevantBases", "type": "int"},
            {"name": "solution", "type": solution},
        ],
    }
    schema = {
        "type": "record",
        "name": "MeanSpectrum",
        "fields": [
            {"name": "sourceId", "type": "long"},
            {"name": "solutionId", "type": "long"},
            {"name": "bpSpec", "type": ["null", spec]},
            {"name": "rpSpec", "type": ["null", "Spectrum"]},
        ],
    }
    width = 51
    record = {
        "sourceId": SOURCE_IDS[0],
        "solutionId": DR4_IDS[0],
        "rpSpec": None,
        "bpSpec": {
            "basisFunctionSetDefId": 0,
            "NRelevantBases": width,
            "solution": {
                "numberOfParameters": width,
                "standardDeviation": 2.,
                "parameters": np.arange(width).tolist(),
                "covariance": np.eye(width)[np.tril_indices(width)].tolist(),
            },
        },
    }
    second = {
        "sourceId": SOURCE_IDS[1],
        "solutionId": DR4_IDS[1],
        "bpSpec": None,
        "rpSpec": {
            "basisFunctionSetDefId": 0,
            "NRelevantBases": 55,
            "solution": {
                "numberOfParameters": 55,
                "standardDeviation": 3.,
                "parameters": np.arange(55).tolist(),
                "covariance": np.eye(55)[np.tril_indices(55)].tolist(),
            },
        },
    }
    path = tmp_path / "dr4.avro"
    with path.open("wb") as stream:
        writer(stream, schema, [record, second])
    batch = read_xp(path)
    np.testing.assert_array_equal(batch.solution_id, DR4_IDS[:2])
    np.testing.assert_array_equal(batch.source_id, SOURCE_IDS[:2])
    np.testing.assert_array_equal(batch.coefficients[0, 0, :width], np.arange(width))
    np.testing.assert_array_equal(batch.coefficients[1, 1], np.arange(55))
    np.testing.assert_array_equal(batch.errors[0, 0, :width], np.full(width, 2.))
    np.testing.assert_array_equal(batch.errors[1, 1], np.full(55, 3.))
    assert np.isnan(batch.coefficients[0, 1]).all()
    assert np.isnan(batch.coefficients[1, 0]).all()


def test_dr4_archive_datalink_and_adql(dr4_frame, tmp_path, monkeypatch):
    path = tmp_path / "mean_spectrum_xp.csv"
    write_ecsv_like(from_dataframe(dr4_frame), path)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as file:
        file.write(path, arcname=path.name)

    client = GaiaArchiveClient()
    calls = []

    def request(url, *, data):
        calls.append((url, data))
        if url.endswith("/tap/sync"):
            result = "src_id\n" + "\n".join(map(str, SOURCE_IDS))
            return gzip.compress(result.encode()), "application/gzip"
        return archive.getvalue(), "application/zip"

    monkeypatch.setattr(client, "_request", request)
    batch = client.fetch_adql("SELECT source_id AS src_id FROM gaiadr4.gaia_source", release="dr4")
    np.testing.assert_array_equal(batch.solution_id, DR4_IDS)
    assert batch.release == "dr4"
    assert calls[0][1]["FORMAT"] == "csv"
    assert calls[1][0].endswith("/data-server/data")
    assert calls[1][1]["RETRIEVAL_TYPE"] == "MEAN_SPECTRUM_XP"
    assert calls[1][1]["RELEASE"] == "Gaia DR4"
    assert calls[1][1]["ID"] == ",".join(map(str, SOURCE_IDS))
    assert calls[1][1]["DATA_STRUCTURE"] == "DATAMODEL_GAIA"
