"""Check DR4 CPU and CUDA agreement, including real archive covariances when provided."""

import os

import numpy as np
import pytest
import test_dr4_mean_parity
import test_dr4_simulator
import torch

import torchgaiaxp as tg

dr4_frame = test_dr4_mean_parity.dr4_frame
small_ensemble = test_dr4_simulator.small_ensemble

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _check_device_values(actual, expected, dtype):
    assert actual.is_cuda
    rtol = 2e-4 if dtype == torch.float32 else 1e-9
    scale = expected.nan_to_num().abs().amax().item()
    torch.testing.assert_close(
        actual.cpu().double(), expected.double(), rtol=rtol, atol=rtol * scale, equal_nan=True
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dr4_mean_on_cuda(dr4_frame, dtype):
    cpu = tg.XPSpectra.from_dataframe(dr4_frame)
    cuda = cpu.to("cuda", dtype)
    grid = np.linspace(370, 1000, 47)
    for operation in (
        lambda xp: xp.calibrate(grid, basis_type="smooth", with_correlation=True),
        lambda xp: xp.convert(np.linspace(1, 59, 37), with_correlation=True),
        lambda xp: xp.generate("DR4_SDSS_Std", error_correction=True)["DR4_SDSS_Std"],
    ):
        expected, actual = operation(cpu), operation(cuda)
        for key in ("flux", "flux_error", "covariance", "mag"):
            if key in expected:
                _check_device_values(actual[key], expected[key], dtype)

    xp = cuda[:1]
    xp.coefficients.requires_grad_()
    flux = xp(torch.linspace(370, 1000, 23, device="cuda", dtype=dtype))
    derivative = torch.autograd.grad(flux.sum(), xp.coefficients)[0]
    assert derivative.is_cuda and derivative.isfinite().all()


def test_dr4_simulation_on_cuda(small_ensemble):
    grid = torch.linspace(345, 1160, 128, dtype=torch.float64)
    flux = 1e-17 * (grid / 500) ** -2
    expected = tg.simulate_spectra(grid, flux)
    actual = tg.simulate_spectra(grid, flux, device="cuda", dtype=torch.float64)
    for name in ("coefficients", "errors", "correlations"):
        _check_device_values(getattr(actual, name), getattr(expected, name), torch.float64)


@pytest.mark.parametrize("operation", [tg.calibrate, tg.convert])
def test_released_dr4_correlations_on_cuda(operation):
    sample = os.getenv("TORCHGAIAXP_DR4_PARQUET")
    if not sample:
        pytest.skip("set TORCHGAIAXP_DR4_PARQUET to an ESA DR4 Parquet sample")
    sampling = np.linspace(370, 1000, 53) if operation is tg.calibrate else np.linspace(1, 59, 53)
    expected, _ = operation(sample, sampling=sampling, with_correlation=True, device="cpu")
    actual, _ = operation(sample, sampling=sampling, with_correlation=True, device="cuda")
    np.testing.assert_array_equal(actual["source_id"], expected["source_id"])
    for name in ("flux", "flux_error", "correlation"):
        keep = actual[name].notna()
        np.testing.assert_array_equal(keep, expected[name].notna())
        a, b = np.stack(actual.loc[keep, name]), np.stack(expected.loc[keep, name])
        assert np.isfinite(a).any(axis=1).all()
        np.testing.assert_allclose(a, b, equal_nan=True, rtol=1e-7, atol=1e-8 * np.nanmax(abs(b)))
