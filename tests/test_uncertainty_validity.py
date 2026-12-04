"""Numerical checks for unavailable and out-of-range uncertainties."""

import pytest
import torch
from conftest import DEVICES

import torchgaiaxp as tg


@pytest.mark.parametrize("field", ["errors", "diagonal_errors", "packed", "dense"])
@pytest.mark.parametrize("all_missing", [False, True])
def test_unknown_uncertainty_on_a_present_band(field, all_missing):
    dtype = torch.float64
    n = 55
    coefficients = torch.ones((1, 2, n), dtype=dtype)
    errors = torch.ones_like(coefficients)
    if field == "dense":
        correlations = torch.eye(n, dtype=dtype).expand(1, 2, n, n).clone()
        if all_missing:
            correlations[0, 0] = torch.nan
        else:
            correlations[0, 0, 1, 0] = torch.nan
    else:
        correlations = torch.zeros((1, 2, n * (n - 1) // 2), dtype=dtype)
        if field in ("errors", "diagonal_errors"):
            errors[0, 0, : n if all_missing else 1] = torch.nan
            if field == "diagonal_errors":
                correlations = None
        else:
            correlations[0, 0, : correlations.shape[-1] if all_missing else 1] = torch.nan
    xp = tg.XPSpectra(coefficients, errors, correlations)
    wavelength = torch.tensor([420.0, 638.0, 780.0], dtype=dtype)
    for mode in False, True, "factor":
        out = xp.calibrate(wavelength, with_correlation=mode)
        assert torch.isfinite(out["flux"]).all()
        assert out["flux_error"].isnan().tolist() == [[True, True, False]]
        if mode is True:
            assert torch.isfinite(out["covariance"][0, -1, -1])
        out = xp.convert(wavelength / 15, with_correlation=mode)
        assert out["flux_error"][0, 0].isnan().all()
        assert out["flux_error"][0, 1].isfinite().all()
    assert xp.generate("DR3_SDSS")["DR3_SDSS"]["flux_error"].isnan().any()


def test_sampled_smooth_retains_missing_uncertainties():
    grid = torch.linspace(440.0, 720.0, 241, dtype=torch.float64)
    errors = torch.ones_like(grid)
    errors[120] = torch.nan
    smooth = tg.Sampled(grid, torch.ones_like(grid), errors).smooth(90.0)
    near_missing = (575.0 < smooth.wavelength) & (smooth.wavelength < 585.0)
    away = (495.0 < smooth.wavelength) & (smooth.wavelength < 510.0)
    assert torch.isfinite(smooth.flux[near_missing]).all()
    assert torch.isnan(smooth.error[near_missing]).all()
    assert torch.isfinite(smooth.error[away]).all()
    unknown = tg.Sampled(grid, torch.ones_like(grid), torch.full_like(grid, torch.nan)).smooth(90.0)
    assert torch.isnan(unknown.error).all()


def test_negative_projected_variances_remain_invalid(monkeypatch):
    dtype = torch.float64
    grid = torch.tensor([430.0, 540.0], dtype=dtype)
    bases = torch.zeros((2, 2, 55), dtype=dtype)
    bases[0, :, :2] = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=dtype)
    merge = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=dtype)
    design = tg.XPDesign(grid, bases, merge, "absolute")
    monkeypatch.setattr(tg.XPDesign, "_default", classmethod(lambda cls, *a, **kw: design))
    monkeypatch.setattr(tg.XPDesign, "internal", classmethod(lambda cls, *a, **kw: design))

    coefficients = torch.ones((2, 2, 55), dtype=dtype)
    e = torch.ones_like(coefficients)
    corr = torch.zeros((2, 2, 55 * 54 // 2), dtype=dtype)
    corr[0, 0, 0] = 2.0
    corr[1, 0, 0] = 1.0 + 2.0 * torch.finfo(dtype).eps
    xp = tg.XPSpectra(coefficients, e, corr)
    for mode in False, True:
        out = xp.calibrate(with_correlation=mode)
        assert torch.isnan(out["flux_error"][0, 0])
        torch.testing.assert_close(out["flux_error"][0, 1].square(), torch.tensor(6.0, dtype=dtype))
        assert out["flux_error"][1, 0] == 0
        converted = xp.convert(grid, with_correlation=mode)
        assert torch.isnan(converted["flux_error"][0, 0, 0])
        assert converted["flux_error"][1, 0, 0] == 0
    info = {
        "release": "dr3", "standardised": False, "design_peak": 1.0,
        "zero_points": [0.0, 0.0], "offsets": [0.0, 0.0], "bands": ["x", "y"],
    }
    monkeypatch.setitem(tg.photometry._USER_SYSTEMS, "test_filter", (design, info))
    photo = xp.generate("test_filter")["test_filter"]["flux_error"]
    assert torch.isnan(photo[0, 0]) and photo[1, 0] == 0
    ev = tg.Evaluation(grid, variance=torch.tensor([-2.0, 1.0], dtype=dtype))
    assert torch.isnan(ev.error[0]) and ev.error[1] == 1.0


@pytest.mark.parametrize("release", ["dr3", "dr4"])
@pytest.mark.parametrize("device", DEVICES)
def test_float32_photometry_covers_all_packaged_systems(release, device):
    # Representable coefficients isolate passband arithmetic from the precision
    # loss that can follow casting a nearly singular fit to float32.
    coefficients = torch.zeros((3, 2, 55), dtype=torch.float64)
    coefficients[..., 0] = torch.tensor([[100.0, 100.0], [300.0, 500.0], [1200.0, 2400.0]])
    e = torch.ones_like(coefficients)
    n = coefficients.shape[-1]
    correlations = torch.zeros((*coefficients.shape[:-1], n * (n - 1) // 2), dtype=coefficients.dtype)
    reference_xp = tg.XPSpectra(coefficients, e, correlations, release=release, input_corrected=True)
    names = tg.systems(release)
    reference = reference_xp.generate(names)
    observed = reference_xp.to(device=device, dtype=torch.float32).generate(names)
    for name in names:
        for key in ("flux", "flux_error", "mag"):
            expected = reference[name][key]
            result = observed[name][key].cpu().double()
            assert torch.equal(torch.isfinite(result), torch.isfinite(expected)), (name, key)
            peak = torch.where(torch.isfinite(expected), expected.abs(), 0.0).max().item()
            torch.testing.assert_close(result, expected, rtol=3e-4, atol=peak * 1e-5, equal_nan=True, msg=f"{name} {key}")
    if release == "dr3":
        assert observed["DR3_Halpha_Custom_AB"]["flux"].dtype == torch.float64
    else:
        assert torch.isfinite(observed["DR4_Gaia_GAIA"]["flux_error"]).all()


def test_xp_uncertainty_identity_and_shared_truncation():
    wavelength = torch.linspace(410.0, 980.0, 25, dtype=torch.float64)
    coefficients = torch.ones((1, 2, 55), dtype=wavelength.dtype)
    errors = torch.linspace(0.4, 1.0, 55, dtype=wavelength.dtype).expand_as(coefficients)
    truncation = torch.tensor([[8, 13]])
    indices = torch.arange(55)
    correlations = 0.25 ** (indices[:, None] - indices).abs().to(wavelength.dtype)
    corr = correlations.expand(1, 2, 55, 55)
    xp = tg.XPSpectra(coefficients, errors, corr, n_relevant=truncation)
    independent = tg.XPSpectra(coefficients, errors, corr, n_relevant=truncation)
    original = xp.evaluate(wavelength).error
    torch.testing.assert_close(
        (xp - independent).evaluate(wavelength).error, original * (2.0 ** 0.5),
        rtol=1e-12, atol=0.0,
    )
    assert (xp - xp).evaluate(wavelength).error.count_nonzero() == 0

    design = tg.XPDesign.absolute(wavelength)
    omitted = indices >= truncation[0, :, None]
    weighted = design.design * design.merge[..., None] * errors[0, :, None, :]
    omitted_design = torch.where(omitted[:, None, :], weighted, 0.0)
    expected = ((omitted_design @ correlations) * omitted_design).sum(dim=(0, 2)).sqrt()
    coherent = (xp - xp.truncated()).evaluate(wavelength).error
    torch.testing.assert_close(coherent[0], expected, rtol=1e-12, atol=0.0)


def test_nested_independent_factors_keep_distinct_lifetimes():
    class Noise(tg.Continuous):
        def evaluate(self, wavelength, uncertainty=True):
            return tg.Evaluation(torch.ones_like(wavelength), torch.ones_like(wavelength)[..., None])

    a, b, c, d = (Noise() for _ in range(4))
    wavelength = torch.linspace(410.0, 980.0, 25, dtype=torch.float64)
    result = ((a + b) - (c + d)).evaluate(wavelength)
    torch.testing.assert_close(result.error, torch.full_like(wavelength, 2.0))


def test_photometry_group_cache_coalesces_aliases_and_bypasses_large_plans(monkeypatch):
    from torchgaiaxp import photometry

    cache = photometry._cached_group_builtin_designs
    cache.cache_clear()
    coefficients = torch.full((1, 2, 55), 500.0, dtype=torch.float64)
    xp = tg.XPSpectra(coefficients, errors=torch.ones_like(coefficients), release="dr4", input_corrected=True)
    names = ["DR4_SDSS", "SDSS", "DR4_JKC"] * 12
    output = xp.generate(names)
    assert tuple(output) == tuple(dict.fromkeys(names))
    assert cache.cache_info().currsize == 1
    torch.testing.assert_close(output["DR4_SDSS"]["flux"], output["SDSS"]["flux"])
    assert output["DR4_SDSS"]["flux"].data_ptr() != output["SDSS"]["flux"].data_ptr()
    reordered = xp.generate(["DR4_JKC", "DR4_SDSS"])
    assert cache.cache_info().hits == 1
    torch.testing.assert_close(reordered["DR4_JKC"]["flux_error"], output["DR4_JKC"]["flux_error"])
    cache.cache_clear()
    monkeypatch.setattr(photometry, "_GROUP_PLAN_BYTE_LIMIT", 1)
    uncached = xp.generate(names)
    assert cache.cache_info().currsize == 0
    torch.testing.assert_close(uncached["DR4_SDSS"]["flux_error"], output["DR4_SDSS"]["flux_error"])


def test_dataframe_colour_equation_without_errors_and_mag_only_reference():
    import pandas as pd

    df_jkc = pd.DataFrame(
        {
            "source_id": [1],
            "DR3_JKC_Std_mag_U": [10.0],
            "DR3_JKC_Std_mag_B": [10.5],
            "DR3_JKC_Std_mag_V": [10.0],
            "DR3_JKC_Std_mag_R": [9.8],
            "DR3_JKC_Std_mag_I": [9.6],
            "DR3_JKC_Std_flux_U": [1e-10],
            "DR3_JKC_Std_flux_B": [1e-10],
            "DR3_JKC_Std_flux_V": [1e-10],
            "DR3_JKC_Std_flux_R": [1e-10],
            "DR3_JKC_Std_flux_I": [1e-10],
        }
    )
    out_jkc = tg.apply_colour_equation(df_jkc, release="dr3")
    assert out_jkc["DR3_JKC_Std_mag_U"].iloc[0] != df_jkc["DR3_JKC_Std_mag_U"].iloc[0]

    df_err = pd.DataFrame(
        {
            "source_id": [1],
            "DR3_Gaia_Vega_mag_G": [15.0],
            "DR3_SDSS_flux_error_u": [1.0],
            "DR3_SDSS_flux_error_g": [1.0],
            "DR3_SDSS_flux_error_r": [1.0],
            "DR3_SDSS_flux_error_i": [1.0],
            "DR3_SDSS_flux_error_z": [1.0],
        }
    )
    out_err = tg.apply_error_correction(df_err, release="dr3")
    assert (out_err["DR3_SDSS_flux_error_g"].iloc[0] > 1.0)


def test_float32_normalised_errors_ignores_truncated_and_cross_band_scales():
    # Truncated basis with huge errors should not underflow small active float32 errors.
    coeff = torch.ones((1, 2, 55), dtype=torch.float64) * 100.0
    errors = torch.full_like(coeff, 1e-5)
    errors[..., 5:] = 1e25
    n_rel = torch.tensor([[5, 5]], dtype=torch.int64)
    xp64 = tg.XPSpectra(coeff, errors, n_relevant=n_rel, truncation=True, release="dr3")
    xp32 = xp64.to(dtype=torch.float32)
    ref = xp64.generate("DR3_SDSS")["DR3_SDSS"]["flux_error"]
    got = xp32.generate("DR3_SDSS")["DR3_SDSS"]["flux_error"].double()
    assert torch.isfinite(got).all() and (got > 0).all()
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=0.0)

    # DR4 cross-band scale disparity + huge errors in BP padded slots (51..54).
    coeff4 = torch.ones((1, 2, 55), dtype=torch.float64) * 100.0
    errors4 = torch.full_like(coeff4, 1e-5)
    errors4[:, 1, :] = 1e20
    errors4[:, 0, 51:] = 1e30
    xp4_64 = tg.XPSpectra(coeff4, errors4, release="dr4", input_corrected=True)
    xp4_32 = xp4_64.to(dtype=torch.float32)
    ref4 = xp4_64.generate("DR4_SDSS")["DR4_SDSS"]["flux_error"]
    got4 = xp4_32.generate("DR4_SDSS")["DR4_SDSS"]["flux_error"].double()
    assert torch.isfinite(got4).all() and (got4 > 0).all()
    torch.testing.assert_close(got4, ref4, rtol=1e-4, atol=0.0)
