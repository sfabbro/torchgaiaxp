"""Regression tests for the spectrum, math, and sampling audit findings."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import MPS_AVAILABLE, frame, make_batch

import torchgaiaxp as tg
from torchgaiaxp import _assets, api
from torchgaiaxp._correction import correct_coefficients
from torchgaiaxp.basis import absolute_design
from torchgaiaxp.cholesky import inverse_square_root_covariance
from torchgaiaxp.dispersion import _SORTED_TABLES, pwl_to_wl, wl_to_pwl
from torchgaiaxp.spectrum import _pad_band_data


@pytest.mark.parametrize("release", ["dr3", "dr4"])
@pytest.mark.parametrize("missing", [False, True])
def test_fit_per_source_wavelengths(release, missing):
    grid = torch.linspace(350, 1040, 171, dtype=torch.float64)
    grids = torch.stack((grid, grid + 1.7))

    def target(x):
        flux = 1e-17 * (500 / x) ** 2
        return torch.where((x > 510) & (x < 530), torch.nan, flux) if missing else flux

    source = tg.Function(target)
    fits = tg.XPSpectra.fit(source, grids, release=release, ridge=1e-8)
    expected = torch.cat([
        tg.XPSpectra.fit(source, row, release=release, ridge=1e-8).coefficients for row in grids
    ])
    assert fits.coefficients.shape == (2, 2, 55)
    torch.testing.assert_close(fits.coefficients, expected, atol=1e-7, rtol=1e-7)


def test_default_calibration_grid_is_isolated():
    xp = tg.XPSpectra.from_batch(make_batch(1, realistic=False))
    first = xp.calibrate()
    expected = first["wavelength"].clone()
    first["wavelength"].zero_()
    _, table_grid = tg.calibrate(xp, return_tensors=False)
    np.testing.assert_array_equal(table_grid, expected.numpy())
    table_grid[:] = 0
    torch.testing.assert_close(xp.calibrate()["wavelength"], expected)


@pytest.mark.parametrize("kind", ["default", "photometric"])
def test_packaged_designs_do_not_expose_shared_storage(kind):
    if kind == "default":
        build = tg.XPDesign.default
    else:
        def build():
            return tg.XPDesign.photometric("DR3_SDSS")

    xp = tg.XPSpectra.from_batch(make_batch(2, realistic=False))
    expected = xp.calibrate() if kind == "default" else xp.generate("DR3_SDSS")["DR3_SDSS"]
    design = build()
    for value in (design.grid, design.design, design.merge, design.packed_basis_products()):
        value.zero_()
    actual = xp.calibrate() if kind == "default" else xp.generate("DR3_SDSS")["DR3_SDSS"]
    for key in ("flux", "flux_error"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, equal_nan=True)
    fresh = build()
    for value in (fresh.grid, fresh.design, fresh.merge, fresh.packed_basis_products()):
        assert torch.count_nonzero(value) > 0


@pytest.mark.skipif(not MPS_AVAILABLE, reason="A supported MPS runtime is unavailable")
def test_mps_containers_and_sampling_can_move_to_cpu_float64():
    xp = tg.XPSpectra.from_batch(make_batch(2, realistic=False), device="mps", dtype=torch.float32)
    wavelength = torch.linspace(400, 950, 20, device="mps")
    design = tg.XPDesign.absolute(wavelength)
    spectra = tg.Sampled(wavelength, wavelength, torch.ones_like(wavelength))
    epochs = tg.XPEpochSpectra(flux=wavelength[None], grid=wavelength)
    host_xp = xp.to("cpu", torch.float64)
    torch.testing.assert_close(host_xp.coefficients, xp.coefficients.cpu().double())
    torch.testing.assert_close(host_xp.source_id, xp.source_id.cpu())
    for host, expected in (
        (design.to("cpu", torch.float64).design, design.design),
        (spectra.to("cpu", torch.float64).flux, spectra.flux),
        (epochs.to("cpu", torch.float64).flux, epochs.flux),
    ):
        torch.testing.assert_close(host, expected.cpu().double())
    torch.testing.assert_close(
        host_xp.calibrate(wavelength)["flux"], host_xp.calibrate(wavelength.cpu())["flux"]
    )


@pytest.mark.skipif(not MPS_AVAILABLE, reason="A supported MPS runtime is unavailable")
def test_mps_default_dtype_and_dense_covariance():
    batch = make_batch(3, realistic=False)
    # Keep absolute covariance entries in the normal float32 range on Metal.
    batch.errors *= 1e4
    data = frame(batch)
    xp = tg.XPSpectra.from_batch(batch, device="mps")
    cpu = tg.XPSpectra.from_batch(batch, dtype=torch.float32)
    assert xp.dtype == batch.tensors(device="mps")["coefficients"].dtype == torch.float32
    assert cpu.to("mps").dtype == tg.XPSpectra.from_batch(batch).to("mps").dtype == torch.float32
    assert tg.XPDesign.default(device="mps").dtype == torch.float32
    assert tg.XPDesign.photometric("DR3_SDSS", device="mps").dtype == torch.float32
    with pytest.raises(ValueError, match="MPS does not support torch.float64"):
        xp.to(dtype=torch.float64)

    wave = torch.linspace(380., 960., 17)
    pseudo = torch.linspace(0., 60., 17)
    for method, grid in (("calibrate", wave), ("convert", pseudo)):
        actual = getattr(xp[1:], method)(grid, with_correlation=True)
        expected = getattr(cpu[1:], method)(grid, with_correlation=True)
        assert actual["covariance"].device.type == "mps"
        peak = expected["covariance"].abs().amax()
        torch.testing.assert_close(actual["covariance"].cpu(), expected["covariance"],
                                   rtol=2e-4, atol=2e-5 * peak, equal_nan=True)
        table, _ = getattr(tg, method)(data, grid, device="mps", with_correlation=True)
        assert table["flux"].iloc[0].dtype == np.float32
    assert tg.calibrate(cpu, wave, device="mps")["flux"].device.type == "mps"
    generated = tg.generate(data, "DR3_SDSS", device="mps", return_tensors=True)
    assert generated["DR3_SDSS"]["flux"].dtype == torch.float32

    observed = xp.evaluate(wave).covariance().cpu()
    reference = cpu.evaluate(wave).covariance()
    torch.testing.assert_close(observed, reference, rtol=2e-4, atol=2e-5 * reference.abs().amax())
    residuals = torch.ones((len(xp), xp.n_bases))
    torch.testing.assert_close(xp.chi2("bp", residuals.to("mps")).cpu(), cpu.chi2("bp", residuals))
    torch.testing.assert_close(xp.inverse_covariance("bp").cpu(), cpu.inverse_covariance("bp"),
                               rtol=1e-4, atol=1e-4)


def test_mps_runtime_guard(monkeypatch):
    from torchgaiaxp import _tensor

    monkeypatch.setattr(_tensor.platform, "mac_ver", lambda: ("14.8.2", (), "arm64"))
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    _tensor._mps_runtime_error.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="require macOS 15"):
            tg.XPDesign.default(device="mps")
        assert tg.XPDesign.default().dtype == torch.float64
    finally:
        _tensor._mps_runtime_error.cache_clear()


@pytest.mark.parametrize(("field", "shape"), [
    ("errors", (1, 2, 51)), ("source_id", (2,)), ("correlations", (1, 2, 51, 51)),
    ("n_parameters", (1,)), ("standard_deviation", (2,)),
])
def test_xpspectra_rejects_inconsistent_shapes(field, shape):
    with pytest.raises(ValueError, match=f"{field} must have shape"):
        tg.XPSpectra(torch.zeros(1, 2, 55), **{field: torch.zeros(shape)})


def test_unknown_width_still_supports_standalone_covariance():
    coefficients = torch.ones((1, 2, 60), dtype=torch.float64)
    correlations = coefficients.new_zeros((1, 2, 60 * 59 // 2))
    xp = tg.XPSpectra(coefficients, errors=coefficients, correlations=correlations)
    torch.testing.assert_close(
        xp.inverse_square_root_covariance("bp")[0], torch.eye(60, dtype=torch.float64)
    )
    with pytest.raises(ValueError, match="design requires 55 coefficients"):
        xp.calibrate()


def test_corrected_spectra_can_be_reused():
    coefficients = torch.full((2, 2, 55), 100.0, dtype=torch.float64)
    coefficients[:, 0, 51:] = 0
    xp = tg.XPSpectra(coefficients=coefficients, release="dr4")
    corrected = xp.corrected()
    assert corrected.input_corrected and corrected.corrected() is corrected
    torch.testing.assert_close(corrected.calibrate()["flux"], xp.calibrate()["flux"])


@pytest.mark.parametrize("method,limits", [("calibrate", (410, 930)), ("convert", (4, 54))])
@pytest.mark.parametrize("with_correlation", ["factor", True])
def test_singleton_grid_with_uncertainties(method, limits, with_correlation):
    xp = tg.XPSpectra.from_batch(make_batch(3, realistic=False))
    xp.correlations[1, 0, 0] = 1.5  # Exercise the dense fallback as well as factor projection.
    grid = torch.linspace(*limits, 17, dtype=xp.dtype)
    sample = getattr(xp, method)
    actual = sample(grid[None], with_correlation=with_correlation)
    expected = sample(grid, with_correlation=with_correlation)
    for key in actual.keys() - {"wavelength", "pseudo_wavelength"}:
        torch.testing.assert_close(actual[key], expected[key], equal_nan=True)


@pytest.mark.parametrize("n_grid", [10, 685])
def test_dataframe_covariance_dispatch_limits_workspace(monkeypatch, n_grid):
    n = 55
    sources = 5000
    data = torch.zeros((1, 2, n), dtype=torch.float64).expand(sources, -1, -1)
    xp = tg.XPSpectra(coefficients=data, errors=data)
    chunk_sizes = []

    def sample(batch, sampling, **options):
        chunk_sizes.append(len(batch))
        return {"factor": None, "covariance": None, "wavelength": sampling}

    def pack(batch, result, **options):
        assert "factor" not in result
        return pd.DataFrame({"source_id": np.arange(len(batch))}), result["wavelength"]

    monkeypatch.setattr(tg.XPSpectra, "calibrate", sample)
    monkeypatch.setattr(api, "_calibrate_or_convert_to_df", pack)
    out, _ = tg.calibrate(xp, np.linspace(350, 1040, n_grid)[None],
                          with_correlation=True, return_tensors=False)
    assert len(chunk_sizes) > 1
    # At least two full factor buffers and one covariance fit in each chunk.
    assert max(chunk_sizes) * 8 * (4 * n_grid * n + n_grid**2) <= 64 << 20
    np.testing.assert_array_equal(out["source_id"], np.arange(sources))


def test_plot_per_source_grids_and_reject_relabeled_flux():
    import matplotlib

    matplotlib.use("Agg")
    xp = tg.XPSpectra.from_batch(make_batch(2, realistic=False))
    grid = torch.linspace(350, 980, 25, dtype=xp.dtype)
    grids = torch.stack((grid, grid + 1))
    sampled = xp.calibrate(grids)
    together = tg.plot_spectra(sampled, multi=True, show_plot=False)[0]
    separate = tg.plot_spectra(sampled, multi=False, show_plot=False)
    for i, line in enumerate(together.axes[0].lines):
        np.testing.assert_array_equal(line.get_xdata(), grids[i].numpy())
        np.testing.assert_array_equal(separate[i].axes[0].lines[0].get_xdata(), grids[i].numpy())
    with pytest.raises(ValueError, match="sampling must match"):
        tg.plot_spectra(sampled, grids + 10, show_plot=False)


def test_integer_tensor_design_accepts_string_device():
    design = tg.XPDesign.absolute(torch.arange(400, 500), device="cpu")
    assert design.grid.dtype == torch.float64


def test_plot_dependency_error_names_installable_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="pip install 'matplotlib>=3.8'"):
        tg.plot_spectra(None)


def test_cached_cpu_tensor_does_not_alias_numpy_asset(monkeypatch):
    values = _assets.instrument_array("default_grid").copy()
    monkeypatch.setattr(_assets, "_TENSORS", {})
    monkeypatch.setattr(_assets, "_npz", lambda *_: {"default_grid": values})
    with torch.inference_mode():
        cached = _assets.tensor("instrument", "default_grid", device="cpu")
    assert not cached.is_inference()
    assert _assets.tensor("instrument", "default_grid", device="cpu") is cached
    assert not np.shares_memory(cached.numpy(), values)


def test_empty_sampled_result_keeps_columns():
    xp = tg.XPSpectra.from_batch(make_batch(1, realistic=False))[:0]
    frame, _ = tg.calibrate(xp, return_tensors=False, with_correlation=True)
    assert frame.empty and list(frame) == ["source_id", "flux", "flux_error", "correlation"]


def test_dispersion_table_not_poisoned_by_inference_mode():
    _SORTED_TABLES.clear()
    with torch.inference_mode():
        _ = wl_to_pwl("bp", torch.tensor([500.0], dtype=torch.float64))
        _ = pwl_to_wl("bp", torch.tensor([20.0], dtype=torch.float64))

    wl = torch.tensor([500.0], dtype=torch.float64, requires_grad=True)
    pwl = wl_to_pwl("bp", wl)
    pwl.sum().backward()
    assert wl.grad is not None and torch.isfinite(wl.grad).all()

    p = torch.tensor([20.0], dtype=torch.float64, requires_grad=True)
    w = pwl_to_wl("bp", p)
    w.sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("release", ["Gaia DR4", " dr4 ", "DR4"])
def test_dispersion_dr4_strict_bounds_for_release_aliases(release):
    with pytest.raises(ValueError, match="tabulated DR4 dispersion range"):
        wl_to_pwl("bp", torch.tensor([10.0], dtype=torch.float64), release=release)
    with pytest.raises(ValueError, match="tabulated DR4 dispersion range"):
        pwl_to_wl("bp", torch.tensor([-1000.0], dtype=torch.float64), release=release)


def test_cholesky_rejects_nonpositive_errors_and_sd():
    eye = torch.eye(3, dtype=torch.float64)
    e = torch.tensor([[1.0, 0.0, 1.0], [1.0, -2.0, 1.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    corr = eye.expand(3, 3, 3).clone()
    out = inverse_square_root_covariance(e, corr)
    assert torch.isnan(out[0]).all()
    assert torch.isnan(out[1]).all()
    assert torch.isfinite(out[2]).all()

    e_pos = torch.ones((3, 3), dtype=torch.float64)
    sd = torch.tensor([0.0, -1.0, 2.0], dtype=torch.float64)
    out_sd = inverse_square_root_covariance(e_pos, corr, sd)
    assert torch.isnan(out_sd[0]).all()
    assert torch.isnan(out_sd[1]).all()
    assert torch.isfinite(out_sd[2]).all()


def test_cholesky_autograd_no_nan_leak_from_invalid_batch_entries():
    e = torch.tensor(
        [[1.0, 2.0, 3.0], [1.0, 0.0, 1.0], [1.0, 2.0, 3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    corr_data = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    corr_data[1, 0, 1] = float("nan")
    corr_data[1, 1, 0] = float("nan")
    corr_data[2] = torch.tensor(
        [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    corr = corr_data.clone().requires_grad_(True)
    sd = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)

    out = inverse_square_root_covariance(e, corr, sd)
    assert torch.isfinite(out[0]).all()
    assert torch.isnan(out[1]).all()
    assert torch.isnan(out[2]).all()

    out[0].sum().backward()
    assert torch.isfinite(e.grad).all()
    assert torch.isfinite(corr.grad).all()
    assert torch.isfinite(sd.grad).all()


def test_basis_dr4_absolute_design_propagates_nan():
    wl = torch.tensor([450.0, float("nan"), 800.0], dtype=torch.float64)
    for band in ("bp", "rp"):
        d = absolute_design(wl, band, release="dr4")
        assert torch.isnan(d[1]).all()
        assert torch.isfinite(d[0]).all()
        assert torch.isfinite(d[2]).all()


def test_basis_dr3_absolute_design_guards_inactive_band_and_preserves_nan():
    wl = torch.tensor([500.0, 1e9, float("inf"), float("-inf"), float("nan")], dtype=torch.float64)
    bp = absolute_design(wl, "bp", release="dr3")
    rp = absolute_design(wl, "rp", release="dr3")
    assert torch.isfinite(bp[0]).all()
    assert (bp[1] == 0).all()
    assert (bp[2] == 0).all()
    assert (bp[3] == 0).all()
    assert (rp[3] == 0).all()
    assert torch.isnan(bp[4]).all()
    assert torch.isnan(rp[4]).all()


def test_fit_empty_batch_and_dtype_mismatch():
    coeffs_empty = torch.empty((0, 2, 55), dtype=torch.float64)
    xp_empty = tg.XPSpectra(coeffs_empty)
    wl = torch.linspace(350.0, 1000.0, 50, dtype=torch.float64)
    fitted = tg.XPSpectra.fit(xp_empty, wl)
    assert len(fitted) == 0
    assert fitted.coefficients.shape == (0, 2, 55)

    xp_f32 = tg.XPSpectra(torch.ones((2, 2, 55), dtype=torch.float32))
    fitted_f64 = tg.XPSpectra.fit(xp_f32, wl, dtype=torch.float64)
    assert fitted_f64.dtype == torch.float64
    assert torch.isfinite(fitted_f64.coefficients).all()


def test_inf_in_missing_band_does_not_poison_present_band():
    coeffs = torch.ones((1, 2, 55), dtype=torch.float64)
    coeffs[0, 1, 0] = float("inf")
    xp = tg.XPSpectra(coeffs)
    wl = torch.tensor([450.0, 550.0, 800.0], dtype=torch.float64)
    out = xp.calibrate(wl)
    assert torch.isfinite(out["flux"][0, 0])
    assert torch.isfinite(out["flux"][0, 1])
    assert torch.isnan(out["flux"][0, 2])


def test_evaluate_design_rejects_non_basic_without_design():
    n_bp, n_rp = _assets.n_bases_for_release(release="dr4")
    coeffs = torch.ones((1, 2, max(n_bp, n_rp)), dtype=torch.float64)
    xp = tg.XPSpectra(coeffs, release="dr4", basis_type="extended")
    with pytest.raises(ValueError, match="Non-basic"):
        xp.evaluate_design(None)


def test_getitem_bool_rejected_and_scalar_int_types_preserve_batch_dim():
    xp = tg.XPSpectra(torch.ones((3, 2, 55), dtype=torch.float64))
    for bad in (True, False, np.bool_(True), torch.tensor(True)):
        with pytest.raises(TypeError):
            _ = xp[bad]

    for idx in (0, -1, np.int64(1), np.int32(-2), torch.tensor(2), torch.tensor(-1, dtype=torch.int32)):
        sub = xp[idx]
        assert len(sub) == 1
        assert sub.coefficients.ndim == 3


def test_pad_band_data_4d_correlation_sets_padded_diagonal_to_one():
    corr = torch.eye(4, dtype=torch.float64).expand(2, 2, 4, 4).clone()
    present = torch.tensor([[True, False], [True, True]])
    padded = _pad_band_data(corr, 6, present, correlation=True)
    assert padded is not None
    assert padded.shape == (2, 2, 6, 6)
    torch.testing.assert_close(padded[0, 0], torch.eye(6, dtype=torch.float64))
    assert torch.isnan(padded[0, 1]).all()
    torch.testing.assert_close(padded[1, 1].diagonal(), torch.ones(6, dtype=torch.float64))


def test_unequal_band_widths_uses_release_metadata(monkeypatch):
    from torchgaiaxp.spectrum import _has_unequal_band_widths

    assert not _has_unequal_band_widths("dr3")
    assert _has_unequal_band_widths("dr4")
    monkeypatch.setattr(_assets, "n_bases_for_release", lambda band=None, release="dr3": (60, 50))
    assert _has_unequal_band_widths("dr3")


def test_packed_basis_products_inference_mode_and_version_invalidation():
    wl = torch.linspace(400.0, 900.0, 10, dtype=torch.float64)
    des = tg.XPDesign.absolute(wl)

    with torch.inference_mode():
        p1 = des.packed_basis_products()
    assert p1 is not None
    assert not p1.is_inference()

    des.design.mul_(2.0)
    p2 = des.packed_basis_products()
    assert p2 is not None
    torch.testing.assert_close(p2, p1 * 4.0)


def test_correct_coefficients_rejects_too_narrow_tensor():
    narrow = torch.ones((1, 2, 10), dtype=torch.float64)
    with pytest.raises(ValueError, match="requires at least"):
        correct_coefficients(narrow, "dr4")
