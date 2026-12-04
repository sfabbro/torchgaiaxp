"""DR4 Archive and instrument-response checks against GaiaXPy 3.0."""

from __future__ import annotations

import gzip
from contextlib import ExitStack
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import MPS_AVAILABLE

from torchgaiaxp import epoch
from torchgaiaxp.archive import GaiaArchiveClient


def test_epoch_batch_rejects_inconsistent_transit_axis():
    grid = torch.arange(3, dtype=torch.float64)
    flux = torch.stack((grid, grid + 1))
    with pytest.raises(ValueError, match="source_id.*one value per transit"):
        epoch.XPEpochSpectra(flux, grid, source_id=torch.tensor([7]))
    with pytest.raises(ValueError, match="grid shape"):
        epoch.XPEpochSpectra(flux, grid.expand(1, -1))
    with pytest.raises(ValueError, match="errors.*same shape"):
        epoch.XPEpochSpectra(flux, grid, errors=grid)


def test_transit_id_decoder_ignores_reserved_fov_bit(epoch_table):
    source = int(epoch_table["source_id"].iloc[0])
    original = epoch.load_epoch_spectra(epoch_table)[source][0]
    ids = torch.tensor(
        [original.transit_id | (1 << 16), original.transit_id | (3 << 15)],
        dtype=torch.int64,
    )
    expected = [replace(original, transit_id=int(transit_id)) for transit_id in ids]
    fields = epoch.decode_transit_id(ids)
    assert fields["fov"].tolist() == [1, 2]
    assert fields["obmt_ns"].tolist() == [record.obmt for record in expected]
    assert fields["obmt_ns"].tolist() == [19 * 204800] * 2
    assert fields["ccd_row"].tolist() == [record.row for record in expected]
    assert fields["af1_ac_pixel"].tolist() == [11, 11]


def test_epoch_resample_preserves_exact_samples_at_masks_and_per_transit_grids():
    grid = torch.tensor(
        [[0.0, 1.0, 1.5, 4.0], [0.5, 1.5, 2.5, 3.0], [0.0, 1.0, 1.5, 4.0]],
        dtype=torch.float64,
    )
    flux = (10 + 2 * grid)[:, None, :].expand(-1, 2, -1).contiguous()
    errors = torch.full_like(flux, 0.1, requires_grad=True)
    valid = torch.ones_like(flux, dtype=torch.bool)
    valid[0, :, 2] = False
    spectra = epoch.XPEpochSpectra(flux, grid, errors=errors, sample_mask=valid)
    target = torch.tensor([0.5, 1.0, 1.5, 2.0, 4.0], dtype=flux.dtype)
    output = spectra.resample(target)
    torch.testing.assert_close(
        output.flux[0, 0], flux.new_tensor([11.0, 12.0, torch.nan, torch.nan, 18.0]), equal_nan=True
    )
    torch.testing.assert_close(output.flux[1, 0, :4], 10 + 2 * target[:4])
    torch.testing.assert_close(output.errors[0, 0, [1, 4]], errors.new_tensor([0.1, 0.1]))
    output.errors.nan_to_num().sum().backward()
    assert torch.isfinite(errors.grad).all()
    torch.testing.assert_close(spectra[0].resample(target).flux[0], output.flux[0], equal_nan=True)


def test_dense_epoch_dataframe_pads_absent_band_and_keeps_invalid_grid_slots():
    frame = pd.DataFrame(
        {
            "bp_flux": [[7.0, 8.0, 9.0, 10.0]],
            "rp_flux": [None],
            "bp_flux_error": [[0.1, 0.1, 0.1, 0.1]],
            "rp_flux_error": [None],
            "bp_pseudo_wavelength": [[0.0, 1.0, np.nan, 3.0]],
            "rp_pseudo_wavelength": [None],
            "bp_masked_samples": ["(0,)"],
            "rp_masked_samples": [None],
        }
    )
    spectra = epoch.XPEpochSpectra.from_dataframe(frame)
    assert spectra.flux.shape == (1, 2, 4)
    target = torch.arange(4, dtype=spectra.dtype)
    resampled = spectra.resample(target)
    torch.testing.assert_close(
        resampled.flux[0, 0], target.new_tensor([torch.nan, 8.0, torch.nan, 10.0]), equal_nan=True
    )
    assert resampled.flux[0, 1].isnan().all()


def test_coadd_requires_common_coordinates_or_explicit_target():
    grid = torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    spectra = epoch.XPEpochSpectra(grid.clone(), grid, source_id=torch.tensor([7, 7]))
    with pytest.raises(ValueError, match="target_grid"):
        spectra.mean_flux(weights="uniform")
    with pytest.raises(ValueError, match="target_grid"):
        spectra.to_sampled()
    target = torch.arange(3, dtype=grid.dtype)
    source, mean, _ = spectra.mean_flux(weights="uniform", target_grid=target)
    assert source.tolist() == [7]
    torch.testing.assert_close(mean, target.unsqueeze(0))


def test_to_sampled_uses_common_grid_and_one_spectrum_per_source():
    grid = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    shared = grid.expand(3, -1).clone()
    shared[1] += 1e-6
    flux = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [10.0, 11.0, 12.0]])
    spectra = epoch.XPEpochSpectra(flux, shared, source_id=torch.tensor([9, 9, 11]))
    converted = spectra.to_sampled()
    torch.testing.assert_close(converted.wavelength, grid)
    torch.testing.assert_close(
        converted(grid), grid.new_tensor([[2.0, 3.0, 4.0], [10.0, 11.0, 12.0]])
    )


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_absent_epoch_band_allows_null_flags(missing):
    frame = pd.DataFrame(
        {
            "bp_flux": [[1.0, 2.0]],
            "rp_flux": [None],
            "bp_pseudo_wavelength": [[0.0, 1.0]],
            "rp_pseudo_wavelength": [None],
            "bp_ccd_proc_flags": [epoch.CROWDING_ENTRY_BIT],
            "rp_ccd_proc_flags": [missing],
            "bp_ccd_info_flags": [3],
            "rp_ccd_info_flags": [missing],
            "bp_crowding_flag": [False],
            "rp_crowding_flag": [missing],
            "bp_obs_time": [11.0],
            "rp_obs_time": [missing],
        }
    )
    spectra = epoch.XPEpochSpectra.from_dataframe(frame)
    assert spectra.ccd_proc_flags.tolist() == [[epoch.CROWDING_ENTRY_BIT, 0]]
    assert spectra.ccd_info_flags.tolist() == [[3, 0]]
    assert spectra.crowding_flag.tolist() == [[False, False]]
    assert torch.isnan(spectra.time[0, 1])
    assert spectra.valid_mask().tolist() == [[[True, True], [False, False]]]


def test_epoch_band_slice_preserves_transit_metadata():
    grid = torch.arange(3, dtype=torch.float64).expand(2, 2, 3).clone()
    grid[:, 1] += 1.0
    flux = grid + 1
    spectra = epoch.XPEpochSpectra(
        flux,
        grid,
        source_id=torch.tensor([7, 8]),
        transit_id=torch.tensor([9, 10]),
        time=torch.tensor([11.0, 12.0]),
        quality_mask=torch.tensor([True, False]),
        ccd_proc_flags=torch.zeros((2, 2), dtype=torch.int64),
    )
    red = spectra[:, 1]
    torch.testing.assert_close(red.grid, grid[:, 1])
    torch.testing.assert_close(red.flux, flux[:, 1])
    assert red.source_id.tolist() == [7, 8] and red.transit_id.tolist() == [9, 10]
    assert red.time.tolist() == [11.0, 12.0] and red.quality_mask.tolist() == [True, False]
    assert red.ccd_proc_flags.shape == (2,)
    assert spectra[-1, 0].source_id.tolist() == [8]
    assert red.to_sampled().flux.shape == (2, 3)


@pytest.mark.parametrize("error_scale", [1e-200, 1e200])
@pytest.mark.parametrize("weights", ["inverse_variance", "uniform"])
def test_epoch_coadd_avoids_squaring_extreme_errors(error_scale, weights):
    grid = torch.arange(2, dtype=torch.float64)
    flux = grid.new_tensor([[1.0, 1.0], [3.0, 3.0]])
    errors = grid.new_tensor([[1.0, 1.0], [2.0, 2.0]]) * error_scale
    spectra = epoch.XPEpochSpectra(flux, grid, errors=errors, source_id=torch.tensor([7, 7]))
    _, mean, rms = spectra.mean_flux(weights=weights)
    expected_flux = 1.4 if weights == "inverse_variance" else 2.0
    expected_rms = (1.25**-0.5) if weights == "inverse_variance" else (5**0.5 / 2)
    torch.testing.assert_close(mean, torch.full_like(mean, expected_flux))
    torch.testing.assert_close(rms / error_scale, torch.full_like(rms, expected_rms))
    target = grid.new_tensor([0.0, 0.5, 1.0])
    _, mean, rms = spectra.mean_flux(weights=weights, target_grid=target)
    torch.testing.assert_close(mean, torch.full_like(mean, expected_flux))
    torch.testing.assert_close(
        rms[0] / error_scale, expected_rms * grid.new_tensor([1.0, 2**-0.5, 1.0])
    )


@pytest.fixture
def epoch_table():
    # IDs exceed float64's exact integer range. The rows are intentionally interleaved.
    first_source = 2**55 + 7
    second_source = first_source + 4
    first_transit = (19 << 17) | (3 << 12) | 11
    sampling = np.linspace(-1.5, 7.0, 18)
    fields = {
        "pseudo_wavelength": sampling,
        "flux": np.linspace(1.0, 2.0, sampling.size),
        "flux_error": np.full(sampling.size, 0.1),
        "masked_samples": np.array([0, 3]),
        "gate": 4,
        "ac_window_centre": 1200.5,
        "ac_ce": 0.4,
        "ac_rate": -0.2,
        "obs_time": 0.0,
        "ccd_info_flags": 0,
        "ccd_proc_flags": 0,
    }

    def row(source_id, transit_id, bands):
        return {
            "source_id": source_id,
            "transit_id": transit_id,
            "window_class": 1,
            **{
                f"{band}_{key}": value if band in bands else None
                for band in ("bp", "rp")
                for key, value in fields.items()
            },
        }

    return pd.DataFrame(
        [
            row(first_source, first_transit, ("bp", "rp")),
            row(second_source, first_transit + (1 << 17), ()),
            row(first_source, first_transit + (2 << 17), ("rp",)),
        ]
    )


def _same_epochs(left, right):
    assert list(left) == list(right)
    assert left.transit_keys == right.transit_keys
    for source in left:
        for epoch_left, epoch_right in zip(left[source], right[source], strict=True):
            for field in ("transit_id", "xp", "fov", "row", "obmt", "al_ce", "gate"):
                assert getattr(epoch_left, field) == getattr(epoch_right, field)
            for field in ("pwl", "flux", "flux_error", "outlier_mask"):
                np.testing.assert_array_equal(
                    getattr(epoch_left, field), getattr(epoch_right, field)
                )


def test_read_archive_epoch_rows_preserves_transits_and_ids(epoch_table, tmp_path):
    expected = epoch.load_epoch_spectra(epoch_table)
    csv = epoch_table.map(
        lambda value: repr(value.tolist()) if isinstance(value, np.ndarray) else value
    )
    payload = csv.to_csv(index=False).encode()
    _same_epochs(epoch.load_epoch_spectra(payload), expected)
    _same_epochs(epoch.load_epoch_spectra(gzip.compress(payload)), expected)
    zipped = BytesIO()
    with ZipFile(zipped, "w") as archive:
        archive.writestr("EPOCH_SPECTRUM_XP.csv", payload)
    _same_epochs(epoch.load_epoch_spectra(zipped.getvalue()), expected)
    path = tmp_path / "epoch.parquet"
    epoch_table.to_parquet(path)
    _same_epochs(epoch.load_epoch_spectra(path), expected)
    second_source = int(epoch_table["source_id"].iloc[1])
    assert expected[second_source] == []
    assert len(expected.get_transit(int(epoch_table["transit_id"].iloc[0]))[1]) == 2
    assert second_source not in epoch.load_epoch_spectra(epoch_table, remove_missing=True)
    assert list(epoch.load_epoch_spectra(epoch_table, source_ids=second_source)) == [second_source]


def test_avro_epoch_preserves_transit_keys_across_photometer_records(monkeypatch, tmp_path):
    import fastavro

    def transit(identifier):
        return {
            "transitId": identifier,
            "wc": "OneD",
            "acq": {"gate": {"gate": "None"}, "window": {"acWinCen": 1.0}},
            "acCentringError": 0.0,
            "acRate": 0.0,
            "obsArs": {"value": 30.0},
            "refPos": {"values": [0.0, 1.0]},
            "values": [2.0, 3.0],
            "errors": [0.1, 0.2],
        }

    records = [
        {"sourceId": 5, "type": "BP", "spec": [transit(21)]},
        {"sourceId": 7, "type": "RP", "spec": []},
        {"sourceId": 6, "type": "BP", "spec": [transit(22)]},
        {"sourceId": 5, "type": "RP", "spec": [transit(21), transit(23)]},
    ]
    monkeypatch.setattr(fastavro, "reader", lambda _: iter(records))
    path = tmp_path / "epoch.avro"
    path.touch()
    loaded = epoch.load_epoch_spectra(path, source_ids=iter([5, 6, 7]), remove_missing=True)
    assert loaded.transit_keys == ((5, 21), (6, 22), (5, 23))
    assert 7 not in loaded
    assert {spectrum.xp for spectrum in loaded.get_transit(21)[1]} == set(epoch.XpType)


@pytest.mark.parametrize("format", ("fits", "ascii.ecsv", "votable", "votable.binary"))
def test_load_other_epoch_file_formats(epoch_table, tmp_path, format):
    table_module = pytest.importorskip("astropy.table")
    data = epoch_table.iloc[:1]
    table = table_module.Table({name: data[name].tolist() for name in data})
    expected = epoch.load_epoch_spectra(data)
    path = tmp_path / "epoch.dat"
    if format == "votable.binary":
        from astropy.io import votable

        votable.from_table(table).to_xml(str(path), tabledata_format="binary")
    else:
        table.write(path, format=format)
    _same_epochs(epoch.load_epoch_spectra(path), expected)


def test_epoch_datalink_uses_dr4_and_preserves_large_ids(epoch_table, monkeypatch):
    archive_source = int(epoch_table["source_id"].iloc[0])
    table = epoch_table[epoch_table["source_id"] == archive_source]
    csv = table.map(lambda value: repr(value.tolist()) if isinstance(value, np.ndarray) else value)
    payload = csv.to_csv(index=False).encode()
    calls = []

    def request(self, url, *, data):
        calls.append((url, dict(data)))
        if url.endswith("/tap/sync"):
            return f"source_id\n{archive_source}\n".encode(), "text/csv"
        return payload, "text/csv"

    monkeypatch.setattr(GaiaArchiveClient, "_request", request)
    loaded = epoch.load_epoch_spectra(
        "SELECT source_id FROM gaiadr4.gaia_source", disable_info=True
    )
    _same_epochs(loaded, epoch.load_epoch_spectra(table))
    assert calls[1][0].endswith("/data-server/data")
    assert calls[1][1]["ID"] == str(archive_source)
    assert calls[1][1]["RELEASE"] == "Gaia DR4"
    assert calls[1][1]["RETRIEVAL_TYPE"] == "EPOCH_SPECTRUM_XP"


@pytest.fixture
def reference():
    pytest.importorskip("h5py")
    return pytest.importorskip("gaiaxpy.xp_epoch_spectra")


@pytest.fixture
def official_hdf5(reference, epoch_table, tmp_path):
    ref = reference
    model = ref.InstrumentModel(
        n_neighbour_samples_per_side=2,
        neighbour_sample_location_in_sample_width=np.array([0.5, 1.0]),
        neighbour_basis_knots=np.array([-1.5, -0.4, 0.4, 1.5]),
        al_basis_knots=np.array([0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 6.0, 6.0, 6.0]),
        al_basis_order=4,
        ref_pwl=3.5,
        ac_polynomial_degree=1,
        ref_ac_coord=1200.0,
        al_flux_loss_ce_polynomial_degree=1,
        ac_flux_loss_ce_polynomial_degree=1,
        ac_flux_loss_ac_rate_polynomial_degree=1,
        ac_ce_clamping_min=-0.3,
        ac_ce_clamping_max=0.3,
    )
    transit = epoch.load_epoch_spectra(epoch_table)[int(epoch_table["source_id"].iloc[0])][0]
    count = 3 * 6 * 16
    params = np.random.default_rng(42).uniform(-1, 1, size=count)
    libraries = {}
    for xp in ref.XpType:
        matching = ref.Calibration(
            obmt_min=transit.obmt,
            obmt_max=transit.obmt + 10_000_000,
            fov=ref.Fov.PRECEDING,
            row=ref.CcdRow.ROW3,
            window_class=ref.XpWindowClass.TWO_D,
            gate=ref.CcdGate.NONE,
            solution=ref.LsqSolution(100 - count, count, 100, 1, 1.1, 2.1, (xp + 1) * params),
        )
        gated = replace(matching, gate=ref.CcdGate.GATE05)
        libraries[xp] = ref.CalibrationLibrary(xp, model, [gated, matching])
    path = tmp_path / "epoch_calibration.h5"
    ref.write_calibration_libraries_hdf5(libraries, path)
    return path


def test_aij_and_archive_loader_match_reference(reference, epoch_table, official_hdf5):
    with ExitStack() as stack:
        local = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        upstream = {
            xp: stack.enter_context(lib)
            for xp, lib in reference.load_calibration_libraries(official_hdf5).items()
        }
        expected = reference.evaluate_aij(epoch_table, upstream, disable_info=True)
        loaded = epoch.load_epoch_spectra(epoch_table)
        _same_epochs(loaded, reference.load_epoch_spectra(epoch_table, disable_info=True))
        direct = epoch.evaluate_aij(epoch_table, local, full=True)
        grouped = epoch.evaluate_aij(loaded, local, return_tensors=True)
        assert direct["source_id"].tolist() == expected["source_id"].tolist()
        assert direct["transit_id"].tolist() == expected["transit_id"].tolist()
        assert direct["window_class"].tolist() == epoch_table["window_class"].tolist()
        for column in ("bp_a_ij", "bp_pwl_neighbour", "rp_a_ij", "rp_pwl_neighbour"):
            for measured, tensor, prior in zip(direct[column], grouped[column], expected[column]):
                if prior is None:
                    assert measured is None and tensor is None
                else:
                    assert isinstance(tensor, torch.Tensor)
                    np.testing.assert_allclose(measured, prior, atol=2e-13, rtol=2e-13)
                    np.testing.assert_array_equal(tensor.numpy(), measured)
        # Last valid OBMT is exclusive. The subsequent transit remains present.
        source = next(iter(loaded))
        transit = loaded[source][0]
        assert (
            local[epoch.XpType.BP].get_calibration(
                transit.obmt + 10_000_000,
                transit.fov,
                transit.row,
                transit.window_class,
                transit.gate,
            )
            is None
        )
        one_d = replace(transit, window_class=epoch.XpWindowClass.ONE_D, gate=epoch.CcdGate.GATE05)
        with pytest.warns(UserWarning, match="No matching calibration"):
            assert epoch.evaluate_aij({source: [one_d]}, local).loc[0, "bp_a_ij"] is None
        fallback = epoch.evaluate_aij({source: [one_d]}, local, recover_non_nominal=True)
        np.testing.assert_array_equal(fallback.loc[0, "bp_a_ij"], direct.loc[0, "bp_a_ij"])


def test_epoch_response_rejects_finite_nonuniform_grid(epoch_table, official_hdf5):
    loaded = epoch.load_epoch_spectra(epoch_table)
    source = next(iter(loaded))
    transit = loaded[source][0]
    pwl = np.array([0.0, 1.0, 3.0])
    transit = replace(transit, pwl=pwl, flux=pwl, flux_error=np.ones_like(pwl), masked_samples=None)
    with ExitStack() as stack:
        libraries = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        with pytest.warns(UserWarning, match="No regular pseudo-wavelength grid"):
            actual = epoch.evaluate_aij({source: [transit]}, libraries)
        assert actual.loc[0, "bp_a_ij"] is None
        with pytest.raises(ValueError, match="regular, increasing"):
            libraries[epoch.XpType.BP].model.get_all_neighbour_samples_pwls(torch.from_numpy(pwl))


def test_epoch_neighbour_design_matches_dr4_reference(reference):
    data = pd.DataFrame(
        {
            "bp_pwl_neighbour": [np.linspace(-13.0, 70.0, 167), None],
            "rp_pwl_neighbour": [None, np.linspace(-11.0, 71.0, 167)],
        }
    )
    expected = reference.evaluate_design(data, disable_info=True)
    actual = epoch.evaluate_design(data)
    for band, count, row in (("bp", 51, 0), ("rp", 55, 1)):
        assert actual.loc[row, f"{band}_design"].shape == (167, count)
        assert actual.loc[1 - row, f"{band}_design"] is None
        np.testing.assert_allclose(
            actual.loc[row, f"{band}_design"],
            expected.loc[row, f"{band}_design"],
            rtol=2e-12,
            atol=1e-13,
        )


@pytest.mark.parametrize("return_tensors", [False, True])
def test_epoch_neighbour_design_chunk_bound(monkeypatch, return_tensors):
    data = pd.DataFrame(
        {
            "bp_pwl_neighbour": [torch.linspace(2, 26, 6), np.linspace(-13, 70, 41), None],
            "rp_pwl_neighbour": [np.linspace(4, 39, 12), None, torch.linspace(3, 31, 11)],
        }
    )
    expected = epoch.evaluate_design(data, return_tensors=return_tensors)
    get_design = epoch.internal_design
    sizes = []

    def record_size(grid, band, **kwargs):
        sizes.append(grid.numel())
        return get_design(grid, band, **kwargs)

    monkeypatch.setattr(epoch, "internal_design", record_size)
    monkeypatch.setattr(epoch, "_EPOCH_DESIGN_CHUNK", 16)
    actual = epoch.evaluate_design(data, return_tensors=return_tensors)
    assert max(sizes) == 16
    assert sum(sizes) == 6 + 41 + 12 + 11
    for band in ("bp", "rp"):
        for result, reference in zip(
            actual[f"{band}_design"], expected[f"{band}_design"], strict=True
        ):
            if reference is None:
                assert result is None
            elif return_tensors:
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
            else:
                np.testing.assert_array_equal(result, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_epoch_response_and_neighbour_design_match_cpu_on_cuda(epoch_table, official_hdf5):
    loaded = epoch.load_epoch_spectra(epoch_table)
    with ExitStack() as stack:
        libraries = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        cpu_aij = epoch.evaluate_aij(loaded, libraries, return_tensors=True)
        gpu_aij = epoch.evaluate_aij(loaded, libraries, device="cuda", return_tensors=True)
    cpu = epoch.evaluate_design(cpu_aij, return_tensors=True)
    gpu = epoch.evaluate_design(gpu_aij, device="cuda", return_tensors=True)
    for band in ("bp", "rp"):
        for key in ("a_ij", "pwl_neighbour", "design"):
            for actual, expected in zip(gpu[f"{band}_{key}"], cpu[f"{band}_{key}"], strict=True):
                if expected is None:
                    assert actual is None
                else:
                    assert actual.is_cuda
                    torch.testing.assert_close(actual.cpu(), expected, atol=5e-12, rtol=5e-12)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="A supported MPS runtime is unavailable")
def test_epoch_public_mps_defaults_are_float32(epoch_table, official_hdf5):
    local = epoch.XPEpochSpectra.from_dataframe(epoch_table, device="mps")
    assert local.flux.device.type == "mps" and local.dtype == torch.float32
    assert local.to("cpu", torch.float64).dtype == torch.float64
    loaded = epoch.load_epoch_spectra(epoch_table)
    with ExitStack() as stack:
        libraries = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        response = epoch.evaluate_aij(loaded, libraries, device="mps", return_tensors=True)
    design = epoch.evaluate_design(response, return_tensors=True)
    for column in ("bp_a_ij", "bp_pwl_neighbour", "bp_design"):
        tensor = design.loc[0, column]
        assert tensor.device.type == "mps" and tensor.dtype == torch.float32
        assert torch.isfinite(tensor.cpu()).all()


@pytest.mark.parametrize("epoch_scaled", [False, True])
def test_source_fit_matches_reference(reference, epoch_table, official_hdf5, epoch_scaled):
    source_id = int(epoch_table["source_id"].iloc[0])
    base = epoch.load_epoch_spectra(epoch_table)[source_id][0]
    knots = torch.tensor([0.0, 0.0, 0.0, 4.0, 6.0, 6.0, 6.0], dtype=torch.float64)
    local_basis = epoch.ScaledBasis(epoch.BSplineBasis(knots, degree=2))
    ref_basis = reference.ScaledBasis(reference.BSplineBasis(knots.numpy(), degree=2))
    intrinsic = torch.tensor([2.0, 1.5, 1.1, 2.4], dtype=torch.float64)
    with ExitStack() as stack:
        local = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        upstream = {
            xp: stack.enter_context(lib)
            for xp, lib in reference.load_calibration_libraries(official_hdf5).items()
        }
        other = replace(base, transit_id=base.transit_id + (1 << 17), pwl=base.pwl + 0.03)
        observations = []
        for gain, observation in zip((0.8, 1.2) if epoch_scaled else (1.0, 1.0), (base, other)):
            response = epoch.evaluate_aij({source_id: [observation]}, local, return_tensors=True)
            response = response.iloc[0]
            design = local_basis.evaluate(response["bp_pwl_neighbour"], observation).mT
            flux = gain * (response["bp_a_ij"] @ design @ intrinsic)
            observations.append(replace(observation, flux=flux.numpy()))
        original = reference.load_epoch_spectra(epoch_table, disable_info=True)[source_id][0]
        reference_epochs = [
            replace(
                original,
                transit_id=observation.transit_id,
                pwl=observation.pwl,
                flux=observation.flux,
            )
            for observation in observations
        ]
        if epoch_scaled:
            local_model = epoch.EpochScaledBasesModel(local_basis)
            reference_model = reference.EpochScaledBasesModel(ref_basis)
        else:
            local_model = epoch.LinearSourceModel(local_basis)
            reference_model = reference.LinearSourceModel(ref_basis)
        measured = epoch.SourceUpdate(observations, local_model, local).solve()
        expected = reference.SourceUpdate(reference_epochs, reference_model, upstream).solve()
        np.testing.assert_allclose(
            measured.design_matrix, expected.design_matrix, atol=2e-13, rtol=2e-13
        )
        np.testing.assert_allclose(
            local_model.apply(measured), reference_model.apply(expected), atol=1e-7, rtol=1e-7
        )
        torch.testing.assert_close(local_model.coefficients, intrinsic, atol=1e-7, rtol=1e-7)
        if epoch_scaled:
            torch.testing.assert_close(local_model.scales, intrinsic.new_tensor([0.8, 1.2]))


def test_calibration_hdf5_writer_roundtrips_in_reference(
    reference, epoch_table, official_hdf5, tmp_path
):
    source = int(epoch_table["source_id"].iloc[0])
    observed = epoch.load_epoch_spectra(epoch_table)[source][0]
    path = tmp_path / "torchgaiaxp_calibration.h5"
    with ExitStack() as stack:
        loaded = epoch.load_calibration_libraries(official_hdf5)
        templates = {xp: stack.enter_context(lib) for xp, lib in loaded.items()}
        records = {}
        for xp, lib in templates.items():
            calibration = lib.get_calibration_for_epoch_spectrum(observed)
            shaped = calibration.solution.parameters.reshape(3, 6, 2, 2, 2, 2)
            calibration = replace(
                calibration, solution=replace(calibration.solution, parameters=shaped)
            )
            records[xp] = epoch.CalibrationLibrary(xp, lib.model, [calibration])
        epoch.write_calibration_libraries_hdf5(records, path)
        upstream = {
            xp: stack.enter_context(lib)
            for xp, lib in reference.load_calibration_libraries(path).items()
        }
        expected = epoch.evaluate_aij(epoch_table, templates)
        actual = reference.evaluate_aij(epoch_table, upstream, disable_info=True)
        np.testing.assert_allclose(
            actual.loc[0, "bp_a_ij"], expected.loc[0, "bp_a_ij"], atol=2e-13, rtol=2e-13
        )


def test_source_fit_omits_bad_measurements_and_preserves_sample_indices(epoch_table, official_hdf5):
    source = int(epoch_table["source_id"].iloc[0])
    observed = epoch.load_epoch_spectra(epoch_table)[source][0]
    full_pwl = observed.pwl.copy()
    flux = observed.flux.copy()
    errors = observed.flux_error.copy()
    pwl = full_pwl.copy()
    pwl[0] = np.nan
    flux[[3, 6]] = [1e12, np.nan]
    errors[[4, 5]] = [0.0, np.inf]
    selected = replace(observed, pwl=pwl, flux=flux, flux_error=errors)
    basis = epoch.ScaledBasis(epoch.TopHatBasis(torch.tensor([-20.0, 0.0, 4.0, 20.0])))
    model = epoch.LinearSourceModel(basis)
    with ExitStack() as stack:
        libraries = {
            xp: stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        fit = epoch.SourceUpdate([selected], model, libraries).solve()
        assert fit.sample_index.tolist() == [1, 2, *range(7, len(pwl))]
        complete = epoch.evaluate_aij({source: [observed]}, libraries, return_tensors=True).iloc[0]
        expected = complete["bp_a_ij"] @ basis.evaluate(complete["bp_pwl_neighbour"]).mT
        torch.testing.assert_close(fit.design_matrix, expected[fit.sample_index])
        assert torch.isfinite(model.coefficients).all()


def _make_instrument_model(**overrides):
    kwargs = {
        "n_neighbour_samples_per_side": 2,
        "neighbour_sample_location_in_sample_width": np.array([0.5, 1.0]),
        "neighbour_basis_knots": np.array([-1.5, -0.4, 0.4, 1.5]),
        "al_basis_knots": np.array([0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 6.0, 6.0, 6.0]),
        "al_basis_order": 4,
        "ref_pwl": 3.5,
        "ac_polynomial_degree": 1,
        "ref_ac_coord": 1200.0,
        "al_flux_loss_ce_polynomial_degree": 1,
        "ac_flux_loss_ce_polynomial_degree": 1,
        "ac_flux_loss_ac_rate_polynomial_degree": 1,
        "ac_ce_clamping_min": -0.3,
        "ac_ce_clamping_max": 0.3,
    }
    kwargs.update(overrides)
    return epoch.InstrumentModel(**kwargs)


def test_instrument_model_validation_and_neighbour_grid_stability():
    # Rejects non-positive, non-increasing, step > 1, and non-integer inverse step
    for bad_locs in ([-0.5, 0.5], [0.0, 0.5], [0.5, 0.5], [1.0, 2.5], [0.3, 0.6]):
        with pytest.raises(ValueError):
            _make_instrument_model(
                n_neighbour_samples_per_side=len(bad_locs),
                neighbour_sample_location_in_sample_width=np.array(bad_locs),
            )
    # 1/3 step rounds to 3 instead of truncating to 2
    third_model = _make_instrument_model(
        n_neighbour_samples_per_side=3,
        neighbour_sample_location_in_sample_width=np.array([1.0 / 3.0, 2.0 / 3.0, 1.0]),
    )
    assert third_model.max_num_of_neighbours_in_one_sample_width == 3

    # Slightly perturbed first step (within float32 tolerance) must not cause grid drift/OOB
    model = _make_instrument_model()
    pwls = torch.linspace(0.0, 59.0, 60, dtype=torch.float64)
    pwls[1] += 1e-6
    grid = model.get_all_neighbour_samples_pwls(pwls)
    assert grid.numel() == (60 - 1) * 2 + 1 + 4
    cal = epoch.Calibration(
        0,
        10,
        epoch.Fov.PRECEDING,
        epoch.CcdRow.ROW1,
        epoch.XpWindowClass.TWO_D,
        epoch.CcdGate.NONE,
        epoch.LsqSolution(1, 3 * 6 * 16, 1, 0, 1.0, 1.0, np.ones(3 * 6 * 16)),
    )
    mat = model.evaluate(cal, pwls, 1200.0, 0.0, 0.0, 0.0)
    assert mat.shape == (60, grid.numel())


def test_lazy_calibration_library_overlapping_intervals_and_gc(tmp_path):
    pytest.importorskip("h5py")
    model = _make_instrument_model()
    sol1 = epoch.LsqSolution(1, 3 * 6 * 16, 1, 0, 1.0, 1.0, np.full(3 * 6 * 16, 1.0))
    sol2 = epoch.LsqSolution(1, 3 * 6 * 16, 1, 0, 1.0, 1.0, np.full(3 * 6 * 16, 2.0))
    c1 = epoch.Calibration(
        0,
        100,
        epoch.Fov.PRECEDING,
        epoch.CcdRow.ROW1,
        epoch.XpWindowClass.TWO_D,
        epoch.CcdGate.NONE,
        sol1,
    )
    c2 = epoch.Calibration(
        20,
        50,
        epoch.Fov.PRECEDING,
        epoch.CcdRow.ROW1,
        epoch.XpWindowClass.TWO_D,
        epoch.CcdGate.NONE,
        sol2,
    )
    mem_lib = epoch.CalibrationLibrary(epoch.XpType.BP, model, [c1, c2])
    path = tmp_path / "overlap.h5"
    epoch.write_calibration_libraries_hdf5({epoch.XpType.BP: mem_lib}, path)
    with epoch.LazyCalibrationLibrary(path, epoch.XpType.BP) as lazy_lib:
        for obmt in (10, 30, 75, 100):
            got = lazy_lib.get_calibration(
                obmt,
                epoch.Fov.PRECEDING,
                epoch.CcdRow.ROW1,
                epoch.XpWindowClass.TWO_D,
                epoch.CcdGate.NONE,
            )
            exp = mem_lib.get_calibration(
                obmt,
                epoch.Fov.PRECEDING,
                epoch.CcdRow.ROW1,
                epoch.XpWindowClass.TWO_D,
                epoch.CcdGate.NONE,
            )
            if exp is None:
                assert got is None
            else:
                assert got is not None and got.obmt_max == exp.obmt_max
                np.testing.assert_array_equal(got.solution.parameters, exp.solution.parameters)
    # __del__ closes file safely
    lib_gc = epoch.LazyCalibrationLibrary(path, epoch.XpType.BP)
    handle = lib_gc._file
    lib_gc.__del__()
    assert not handle.id


def test_epoch_nullable_dtypes_and_single_band_tables(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    big_id = 2**55 + 7
    df = pd.DataFrame(
        {
            "source_id": pd.Series([big_id, pd.NA], dtype="Int64"),
            "transit_id": pd.Series([big_id + 2, pd.NA], dtype="Int64"),
            "bp_flux": [[1.0, 2.0], [3.0, 4.0]],
            "bp_flux_error": [[0.1, 0.2], [0.1, 0.2]],
            "bp_pseudo_wavelength": [[0.0, 1.0], [0.0, 1.0]],
            "bp_masked_samples": [[0], []],
            "bp_obs_time": pd.Series([10.0, pd.NA], dtype="Float64"),
            "bp_crowding_flag": pd.Series([True, pd.NA], dtype="boolean"),
            "bp_ccd_proc_flags": pd.Series([epoch.CROWDING_ENTRY_BIT, pd.NA], dtype="Int64"),
            "quality_mask": pd.Series([True, pd.NA], dtype="boolean"),
        }
    )
    ep = epoch.XPEpochSpectra.from_dataframe(df)
    assert ep.flux.shape == (2, 2, 2)
    assert ep.source_id.tolist() == [big_id, -1]
    assert ep.transit_id.tolist() == [big_id + 2, -1]
    assert ep.crowding_flag.tolist() == [[True, False], [False, False]]
    assert ep.quality_mask.tolist() == [True, False]
    assert ep.ccd_proc_flags.tolist() == [[epoch.CROWDING_ENTRY_BIT, 0], [0, 0]]
    assert torch.isnan(ep.flux[:, 1]).all() and torch.isnan(ep.errors[:, 1]).all()
    assert not ep.sample_mask[:, 1].any()

    pq_path = tmp_path / "nullable_single_band.parquet"
    pq.write_table(
        pa.table(
            {
                "source_id": pa.array([big_id, None], type=pa.int64()),
                "rp_flux": pa.array([[5.0, 6.0], [7.0, 8.0]], type=pa.list_(pa.float64())),
                "rp_pseudo_wavelength": pa.array(
                    [[0.0, 1.0], [0.0, 1.0]], type=pa.list_(pa.float64())
                ),
                "quality_mask": pa.array([True, None], type=pa.bool_()),
            }
        ),
        pq_path,
    )
    ep_pq = epoch.XPEpochSpectra.from_parquet(pq_path)
    assert ep_pq.source_id.tolist() == [big_id, -1]
    assert ep_pq.quality_mask.tolist() == [True, False]
    assert ep_pq.flux.shape == (2, 2, 2) and torch.isnan(ep_pq.flux[:, 0]).all()


def test_epoch_indexing_resample_monotonicity_and_rp_only_sorting():
    # Per-band [2, G] grid disambiguated even after slicing to len == 2
    grid_2g = torch.tensor([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]], dtype=torch.float64)
    ep = epoch.XPEpochSpectra(
        flux=torch.ones((4, 2, 3), dtype=torch.float64),
        grid=grid_2g,
        source_id=torch.tensor([1, 1, 2, 2]),
    )
    with pytest.raises(TypeError):
        _ = ep[True]
    with pytest.raises(TypeError):
        _ = ep[:, False]
    with pytest.raises(TypeError):
        _ = ep[torch.tensor(True)]
    t0_b1 = ep[torch.tensor(0), 1]
    assert t0_b1.flux.shape == (1, 3) and t0_b1.source_id.tolist() == [1]
    torch.testing.assert_close(t0_b1.grid, grid_2g[1])

    ep2 = ep[:2]
    assert ep2[0].grid.shape == (2, 3)
    torch.testing.assert_close(ep2[:, 1].grid, grid_2g[1])
    torch.testing.assert_close(ep2._sample_grid()[0, 1], grid_2g[1])
    torch.testing.assert_close(ep2._sample_grid()[1, 0], grid_2g[0])

    # Decreasing grid in resample raises ValueError (including across NaNs)
    bad = epoch.XPEpochSpectra(
        flux=torch.ones((1, 4), dtype=torch.float64),
        grid=torch.tensor([[0.0, 2.0, torch.nan, 1.0]], dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        bad.resample(torch.tensor([0.5, 1.5], dtype=torch.float64))

    # RP-only transits sort by RP time when BP time is NaN
    rp_only = epoch.XPEpochSpectra(
        flux=torch.tensor([[[torch.nan], [2.0]], [[torch.nan], [1.0]]], dtype=torch.float64),
        grid=torch.tensor([0.0], dtype=torch.float64),
        source_id=torch.tensor([42, 42]),
        time=torch.tensor([[torch.nan, 20.0], [torch.nan, 10.0]], dtype=torch.float64),
    )
    _, flux_pad, _, time_pad, _ = rp_only.group_by_source()
    assert time_pad[0, :, 1].tolist() == [10.0, 20.0]
    assert flux_pad[0, :, 1, 0].tolist() == [1.0, 2.0]


def test_epoch_fit_edge_cases(epoch_table, official_hdf5):
    # 0-D scalar pwl in BSplineBasis.evaluate
    knots = torch.tensor([0.0, 0.0, 0.0, 4.0, 6.0, 6.0, 6.0], dtype=torch.float64)
    bs = epoch.BSplineBasis(knots, degree=2)
    val = bs.evaluate(torch.tensor(2.0, dtype=torch.float64))
    assert val.shape == (bs.n_bases,) and torch.isfinite(val).all()

    # SourceUpdate accepts lowercase string keys and EpochScaledBasesModel.sample casts scales
    source_id = int(epoch_table["source_id"].iloc[0])
    obs = epoch.load_epoch_spectra(epoch_table)[source_id][0]
    model = epoch.EpochScaledBasesModel(bs)
    with ExitStack() as stack:
        libs = {
            xp.name.lower(): stack.enter_context(lib)
            for xp, lib in epoch.load_calibration_libraries(official_hdf5).items()
        }
        epoch.SourceUpdate([obs], model, libs).solve()
    model.scales = model.scales.to(torch.float32)
    sampled = model.sample(torch.tensor([1.0, 2.0], dtype=torch.float64), obs)
    assert sampled.dtype == torch.float64 and torch.isfinite(sampled).all()


def test_epoch_io_edge_cases(epoch_table):
    from torchgaiaxp._epoch_io import _epoch_array, _records_for_row

    # _epoch_array handles None / pd.NA sequences
    np.testing.assert_allclose(
        _epoch_array([1.0, None, pd.NA, 3.0]), np.array([1.0, np.nan, np.nan, 3.0]), equal_nan=True
    )
    np.testing.assert_array_equal(
        _epoch_array([0, None, pd.NA, 3], dtype=np.int64), np.array([0, 3])
    )

    # _records_for_row handles null/empty/NaN obs_ars and float-formatted int strings
    row = epoch_table.iloc[0].to_dict()
    row["window_class"] = "1.0"
    row["bp_gate"] = "4.0"
    for bad_ars in (None, pd.NA, "", np.nan, "nan"):
        row["bp_obs_ars"] = bad_ars
        recs = _records_for_row(row)
        assert recs[0].obs_ars == 30.0
    row_empty = dict(row, bp_gate="")
    with pytest.raises(ValueError, match="bp_gate"):
        _records_for_row(row_empty)

    # Case-insensitive Int64 CSV header + ZIP skips directories and metadata/sampling CSVs
    csv_df = epoch_table.iloc[:1].map(
        lambda v: repr(v.tolist()) if isinstance(v, np.ndarray) else v
    )
    csv_df = csv_df.rename(columns={"source_id": "SOURCE_ID", "transit_id": "TRANSIT_ID"})
    payload = csv_df.to_csv(index=False).encode()
    zipped = BytesIO()
    with ZipFile(zipped, "w") as archive:
        archive.writestr("subdir/", "")
        archive.writestr("subdir/foo_metadata.csv", "field,value\ndata_release,DR4\n")
        archive.writestr("subdir/foo_sampling.csv", "pwl\n0.0\n")
        archive.writestr("subdir/EPOCH_SPECTRUM_XP.csv", payload)
    loaded = epoch.load_epoch_spectra(zipped.getvalue())
    expected_sid = int(epoch_table["source_id"].iloc[0])
    assert list(loaded) == [expected_sid]
    assert loaded[expected_sid][0].transit_id == int(epoch_table["transit_id"].iloc[0])
