"""Continuous algebra, projection, devices, dtypes, and bug regression tests."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import DEVICES, drop_bands, make_batch, planck

import torchgaiaxp as tg
from torchgaiaxp import Constant, Sampled, XPDesign, XPSpectra
from torchgaiaxp.design import _PACKED_DESIGN_CACHE, _default_internal_design


def test_xp_is_continuous_and_matches_calibrate(batch):
    xp = XPSpectra.from_batch(batch)
    wl = torch.linspace(400, 900, 51, dtype=torch.float64)
    assert torch.allclose(xp(wl), xp.calibrate(wl)["flux"])


def test_default_convert_cache_preserves_grid_isolation_and_gradients(batch):
    xp = XPSpectra.from_batch(batch)
    _default_internal_design.cache_clear()
    _PACKED_DESIGN_CACHE.clear()
    with torch.inference_mode():
        first = xp.convert()
        first["pseudo_wavelength"].zero_()

    xp.coefficients.requires_grad_()
    xp.errors.requires_grad_()
    second = xp.convert()
    grid = torch.linspace(0, 60, 600, dtype=xp.dtype, requires_grad=True)
    explicit = xp.convert(grid)
    torch.testing.assert_close(second["pseudo_wavelength"], grid)
    torch.testing.assert_close(second["flux"], explicit["flux"])
    torch.testing.assert_close(second["flux_error"], explicit["flux_error"])
    (second["flux"].sum() + second["flux_error"].sum()).backward()
    assert xp.coefficients.grad.isfinite().all()
    assert xp.errors.grad.isfinite().all()
    assert torch.autograd.grad(explicit["flux"].sum(), grid)[0].isfinite().all()


def test_per_source_grids(batch):
    xp = XPSpectra.from_batch(batch)
    wl = torch.linspace(400, 900, 51, dtype=torch.float64)
    grids = wl * torch.linspace(1.0, 1.1, len(xp), dtype=torch.float64).unsqueeze(-1)
    flux = xp(grids)
    for i in range(len(xp)):
        assert torch.allclose(flux[i], xp[i](grids[i])[0])


def test_algebra_and_self_correlation(batch):
    xp = XPSpectra.from_batch(batch)
    wl = torch.linspace(450, 850, 41, dtype=torch.float64)
    hi_wl = torch.linspace(300, 1100, 40001, dtype=torch.float64)
    trans = Sampled(hi_wl, 0.5 + 0.4 * torch.sin(hi_wl / 3.0))  # R >> XP
    expr = 2.0 * xp * trans + Constant(torch.ones(len(xp))) - xp / 4
    ev = expr.evaluate(wl)
    ref = xp.evaluate(wl)
    t = trans(wl)
    assert torch.allclose(ev.flux, 2 * ref.flux * t + 1 - ref.flux / 4)
    # Same XP factor appears twice (correlated): factor stays rank-110 and ev.error is exact.
    assert ev.factor.shape == ref.factor.shape
    jac = (2 * t - 0.25).unsqueeze(-1)
    combined = (jac * ref.factor).square().sum(-1).sqrt()
    assert torch.allclose(ev.error, combined)

    # (xp - xp) and (xp / xp) cancel correlated uncertainty to 0.
    ev_diff = (xp - xp).evaluate(wl)
    assert torch.allclose(ev_diff.flux, torch.zeros_like(ev_diff.flux))
    assert float(ev_diff.error.abs().max()) == 0.0
    ev_ratio = (xp / xp).evaluate(wl)
    assert torch.allclose(ev_ratio.error, torch.zeros_like(ev_ratio.error), atol=1e-14)


def test_sampled_errors_and_smoothing():
    wl = torch.linspace(500, 600, 10001, dtype=torch.float64)
    flux = torch.ones_like(wl)
    flux[(wl > 549.95) & (wl < 550.05)] = 0.0  # unresolved line
    s = Sampled(wl, flux, 0.01 * torch.ones_like(wl))
    low = s.smooth(1000.0)
    depth = 1 - low(torch.tensor([550.0], dtype=torch.float64))
    assert 0 < float(depth) < 0.3  # diluted by a 0.55 nm FWHM LSF
    eq_width = torch.trapezoid(1 - torch.nan_to_num(low.flux, nan=1.0), low.wavelength)
    eq_in = torch.trapezoid(1 - flux, wl)
    assert math.isclose(float(eq_width), float(eq_in), rel_tol=0.02)  # EW conserved
    assert float(low.error[torch.isfinite(low.error)].max()) < 0.01

    with pytest.raises(ValueError):
        Sampled(torch.tensor([600.0, 500.0]), torch.ones(2)).smooth(100.0)


def test_integrate_against_passband_and_missing_band(batch):
    xp = XPSpectra.from_batch(batch)
    wl = torch.linspace(500, 700, 401, dtype=torch.float64)
    box = Sampled(wl, torch.ones_like(wl))
    flux, err = xp.integrate(box, wl, photon=False)
    ref = xp(wl)
    assert torch.allclose(flux, torch.trapezoid(ref, wl) / 200.0)
    assert (err > 0).all()

    # Missing RP band integrated over 700-900 nm must return NaN (not 0.0).
    xp_miss = XPSpectra.from_batch(drop_bands(make_batch(4, realistic=False)))
    wl_red = torch.linspace(700, 900, 51, dtype=torch.float64)
    box_red = Sampled(wl_red, torch.ones_like(wl_red))
    f_red, e_red = xp_miss.integrate(box_red, wl_red, photon=False)
    assert torch.isnan(f_red[1]) and torch.isnan(e_red[1])
    assert torch.isfinite(f_red[0]) and torch.isfinite(e_red[0])


def test_indexing_band_scalar_dispersion_and_autograd():
    batch = drop_bands(make_batch(4, realistic=False))
    xp = XPSpectra.from_batch(batch)

    # Negative indexing & bounds check
    last = xp[-1]
    assert len(last) == 1
    assert torch.allclose(last.coefficients[0], xp.coefficients[-1])
    with pytest.raises(IndexError):
        _ = xp[10]
    with pytest.raises(IndexError):
        _ = xp[-10]

    # band() case-insensitivity & missing band -> NaN
    wl = torch.linspace(700, 900, 21, dtype=torch.float64)
    assert torch.allclose(xp.band("BP", wl), xp.band("bp", wl), equal_nan=True)
    assert torch.isnan(xp.band("rp", wl)[1]).all()
    with pytest.raises(ValueError):
        xp.band("invalid", wl)

    # 0D scalar wavelength
    f0 = xp(torch.tensor(550.0, dtype=torch.float64))
    assert f0.shape == (len(xp),)
    assert torch.allclose(f0, xp(torch.tensor([550.0], dtype=torch.float64)).squeeze(-1), equal_nan=True)

    # Dispersion preserves dtype/device & validates band
    wl32 = torch.tensor([450.0, 600.0], dtype=torch.float32)
    pwl32 = tg.wl_to_pwl("bp", wl32)
    assert pwl32.dtype == torch.float32
    assert tg.pwl_to_wl("bp", pwl32).dtype == torch.float32
    with pytest.raises(ValueError):
        tg.wl_range("bad")

    # float32 _mag autograd stays finite even when another source in batch has negative flux
    xp32 = XPSpectra.from_batch(make_batch(3, realistic=False), dtype=torch.float32)
    xp32.coefficients.requires_grad_(True)
    xp32.coefficients.data[0] = -xp32.coefficients.data[0].abs()
    res = xp32.generate("DR3_SDSS")["DR3_SDSS"]
    torch.nan_to_num(res["mag"][1:]).sum().backward()
    assert torch.isfinite(xp32.coefficients.grad).all()


def test_fit_recovers_xp_coefficients():
    truth = XPSpectra.from_batch(make_batch(n=3))
    wl = torch.linspace(330, 1050, 721, dtype=torch.float64)
    fitted = XPSpectra.fit(truth, wl, rcond=1e-12)
    assert (fitted(wl) - truth(wl)).abs().max() < 1e-6 * truth(wl).abs().max()


def test_fit_of_smooth_sed_is_close():
    sed = planck(5800.0)
    wl = torch.linspace(340, 1000, 331, dtype=torch.float64)
    xp = XPSpectra.fit(sed)
    rel = (xp(wl) - sed(wl)).abs().max() / sed(wl).max()
    assert rel < 1e-2


def test_shift_per_source(batch):
    xp = XPSpectra.from_batch(batch)
    z = torch.linspace(0, 0.1, len(xp), dtype=torch.float64)
    wl = torch.linspace(450, 850, 21, dtype=torch.float64)
    shifted = xp.shift(z)(wl)
    assert torch.allclose(shifted, xp(wl / (1 + z).unsqueeze(-1)))


def test_gradients_flow_to_coefficients_and_wavelength(batch):
    xp = XPSpectra.from_batch(batch)
    xp.coefficients.requires_grad_(True)
    wl = torch.linspace(450, 850, 21, dtype=torch.float64, requires_grad=True)
    xp(wl).sum().backward()
    assert torch.isfinite(xp.coefficients.grad).all()
    assert torch.isfinite(wl.grad).all() and (wl.grad != 0).any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_devices_and_dtypes_are_honoured(batch, device, dtype):
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS has no float64")
    ref = XPSpectra.from_batch(batch)
    xp = XPSpectra.from_batch(batch, device=device, dtype=dtype)
    wl = torch.linspace(400, 900, 51, device=device, dtype=dtype)
    outputs = [
        xp(wl),
        xp.calibrate()["flux"],
        xp.calibrate(wl)["flux_error"],
        xp.convert()["flux"],
        xp.generate("DR3_SDSS_Std")["DR3_SDSS_Std"]["flux"],
        (xp * Sampled(wl, torch.ones_like(wl))).evaluate(wl).factor,
        XPDesign.absolute(wl).design,
        tg.wl_to_pwl("bp", wl),
    ]
    for out in outputs:
        assert out.device.type == torch.device(device).type and out.dtype == dtype
    tol = 1e-3 if dtype == torch.float32 else 1e-10
    want = ref(wl.cpu().double())
    got = xp(wl).cpu().double()
    assert torch.allclose(got, want, rtol=tol, atol=tol * want.abs().max())
    moved = ref.to(device, dtype)
    assert moved.coefficients.device.type == torch.device(device).type
    assert moved.n_relevant.dtype == torch.int64


def test_float32_continuous_scale_safety_division_and_integrate():
    wl32 = torch.linspace(450.0, 850.0, 41, dtype=torch.float32)
    wl64 = wl32.double()
    # Calibrated Gaia-like 1e-20 fluxes and 1e-23 errors in float32.
    fa = torch.full_like(wl32, 2e-20)
    fb = torch.full_like(wl32, 1e-20)
    ea = torch.full_like(wl32, 3e-23)
    eb = torch.full_like(wl32, 4e-23)
    sa32 = Sampled(wl32, fa, ea)
    sb32 = Sampled(wl32, fb, eb)
    sa64 = Sampled(wl64, fa.double(), ea.double())
    sb64 = Sampled(wl64, fb.double(), eb.double())

    # Division must not overflow inv.square() ~ 1e40 or underflow 1e-23 errors.
    ev32 = (sa32 / sb32).evaluate(wl32)
    ev64 = (sa64 / sb64).evaluate(wl64)
    assert torch.isfinite(ev32.error).all() and (ev32.error > 0).all()
    torch.testing.assert_close(ev32.error.double(), ev64.error, rtol=1e-5, atol=0.0)

    # Factor-only Evaluation.error with 1e-23 float32 factors must not underflow to 0.
    fac = torch.full((4, 110), 1e-23, dtype=torch.float32)
    ev_fac = tg.Evaluation(torch.zeros(4, dtype=torch.float32), factor=fac)
    torch.testing.assert_close(
        ev_fac.error.double(), torch.full((4,), 1e-23 * (110.0**0.5), dtype=torch.float64), rtol=1e-5, atol=0.0
    )

    # Integrate and smooth preserve 1e-23 float32 uncertainties without underflow.
    box32 = Sampled(wl32, torch.ones_like(wl32))
    box64 = Sampled(wl64, torch.ones_like(wl64))
    _, err32 = sa32.integrate(box32, wl32, photon=False)
    _, err64 = sa64.integrate(box64, wl64, photon=False)
    assert torch.isfinite(err32) and err32 > 0
    torch.testing.assert_close(err32.double(), err64, rtol=1e-4, atol=0.0)

    sm32 = sa32.smooth(50.0)
    finite_sm = sm32.error[torch.isfinite(sm32.error)]
    assert finite_sm.numel() > 0 and (finite_sm > 0).all()


def test_integrate_moves_wavelength_to_passband_device_and_dtype(batch):
    xp = XPSpectra.from_batch(batch, dtype=torch.float32)
    wl_cpu64 = torch.linspace(500.0, 700.0, 51, dtype=torch.float64)
    dev = "mps" if "mps" in DEVICES else "cpu"
    box = Sampled(wl_cpu64.to(device=dev, dtype=torch.float32), torch.ones(51, device=dev, dtype=torch.float32))
    flux, err = xp.to(device=dev, dtype=torch.float32).integrate(box, wl_cpu64, photon=True)
    assert flux.device.type == torch.device(dev).type and torch.isfinite(flux).all()
    assert err.device.type == torch.device(dev).type and torch.isfinite(err).all()


def test_combined_add_sub_broadcasts_uncertainty_batch_shape(batch):
    xp1 = XPSpectra.from_batch(batch)[:1]
    wl = torch.linspace(450.0, 850.0, 21, dtype=torch.float64)
    offset = Constant(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    ev = (xp1 + offset).evaluate(wl)
    assert ev.flux.shape == (3, 21)
    assert ev.factor.shape[:2] == (3, 21)
    assert ev.error.shape == (3, 21)

    s1 = Sampled(wl, torch.ones((1, 21), dtype=torch.float64), torch.full((1, 21), 0.1, dtype=torch.float64))
    ev_s = (s1 - offset).evaluate(wl)
    assert ev_s.flux.shape == (3, 21)
    assert ev_s.variance.shape == (3, 21)
    assert ev_s.error.shape == (3, 21)


def test_sampled_validation_exact_knots_and_smooth_grid():
    with pytest.raises(ValueError):
        Sampled(torch.tensor([500.0]), torch.tensor([1.0]))

    wl = torch.tensor([400.0, 500.0, 600.0], dtype=torch.float64)
    s = Sampled(wl, torch.tensor([1.0, math.nan, 3.0], dtype=torch.float64))
    got = s(torch.tensor([400.0, 600.0], dtype=torch.float64))
    torch.testing.assert_close(got, torch.tensor([1.0, 3.0], dtype=torch.float64))

    s_ok = Sampled(torch.linspace(500.0, 600.0, 101, dtype=torch.float64), torch.ones(101, dtype=torch.float64))
    with pytest.raises(ValueError):
        s_ok.smooth(0.0)
    with pytest.raises(ValueError):
        s_ok.smooth(-10.0)
    with pytest.raises(ValueError):
        s_ok.smooth(100.0, oversample=0)
    sm = s_ok.smooth(100.0)
    assert sm.wavelength.dtype == torch.float64
    assert sm.wavelength[0] == s_ok.wavelength[0] and sm.wavelength[-1] == s_ok.wavelength[-1]
