"""Check the DR4 simulator against the released instrument models."""

from itertools import islice

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import MPS_AVAILABLE

import torchgaiaxp as tg
from torchgaiaxp import _assets, simulator


@pytest.fixture
def small_ensemble(monkeypatch):
    """Run both implementations on the same seven members of each official ensemble."""
    original = _assets.tensor

    def model_tensor(store, key, *args, **kwargs):
        value = original(store, key, *args, **kwargs)
        if store == "simulator" and key.rsplit("/", 1)[1] in {
            "lsf_parameters",
            "dispersion_parameters",
            "response",
        }:
            return value[:7]
        return value

    monkeypatch.setattr(_assets, "tensor", model_tensor)
    monkeypatch.setattr(simulator, "_MODEL_CHUNK", 3)


def test_simulation_parity_and_parquet(tmp_path, monkeypatch, small_ensemble):
    pytest.importorskip("gaiaxpy")
    from gaiaxpy.simulator.model import InstrumentModel
    from gaiaxpy.simulator.simulator import _simulate

    original = InstrumentModel.iter_parameters
    monkeypatch.setattr(InstrumentModel, "iter_parameters", lambda self: islice(original(self), 7))
    grid = np.linspace(343.1, 1092.4, 173)
    spectra = pd.DataFrame(
        {
            "source_id": np.array([2**60 + 1, 2**60 + 11], dtype=np.int64),
            "flux": [1e-17 * (500 / grid) ** 2, 1e-17 * np.exp(-(((grid - 670) / 100) ** 2))],
        }
    )
    sampled_path = tmp_path / "sampled.parquet"
    spectra.to_parquet(sampled_path)
    actual, sampling = tg.simulate(
        sampled_path, grid, save_file=True, output_path=tmp_path, output_file="simulated"
    )
    expected, _ = _simulate(spectra, grid, save_file=False, parallel=False, disable_info=True)
    assert actual.columns.tolist() == expected.columns.tolist()
    np.testing.assert_array_equal(sampling, grid)
    for column in expected:
        if "coeff" in column:
            np.testing.assert_allclose(
                np.stack(actual[column]), np.stack(expected[column]), atol=1e-9, rtol=1e-8
            )
        else:
            np.testing.assert_array_equal(actual[column], expected[column])
    calibrated, wavelength = tg.calibrate(tmp_path / "simulated.parquet", release="dr4")
    assert len(wavelength) == 685
    assert np.isfinite(np.stack(calibrated["flux"])).all()


def test_simulation_gradients_and_single_band(small_ensemble):
    grid = torch.linspace(350.0, 1090.0, 55, dtype=torch.float64, requires_grad=True)
    flux = torch.full_like(grid, 1e-17, requires_grad=True)
    xp = tg.simulate_spectra(grid, flux, band="bp", output_correction=False)
    assert xp.release == "dr4" and xp.input_corrected
    assert xp.n_parameters.tolist() == [[51, 0]]
    assert xp.present.tolist() == [[True, False]]
    assert torch.isfinite(xp.errors[0, 0]).all()
    loss = xp.coefficients[0, 0, 0]
    grad_grid, grad_flux = torch.autograd.grad(loss, (grid, flux))
    assert grad_grid.isfinite().all()
    assert grad_flux.isfinite().all() and grad_flux.abs().sum() > 0


def test_full_ensemble_saves_bounded_backward_storage():
    grid = torch.linspace(345, 1100, 35, dtype=torch.float64)
    flux = (1e-17 * (500 / grid) ** 2).requires_grad_()
    saved_bytes = 0

    def track(tensor):
        nonlocal saved_bytes
        saved_bytes += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track, lambda tensor: tensor):
        xp = tg.simulate_spectra(grid, flux, band="bp", output_correction=False)
    # A retained response for all 1,000 BP models alone would exceed 600 MiB.
    assert saved_bytes < 32 << 20
    gradient, = torch.autograd.grad(xp.coefficients[0, 0, 0], (flux,))
    assert gradient.isfinite().all() and gradient.abs().sum() > 0


def test_simulate_float64_inputs_on_mps(small_ensemble):
    if not MPS_AVAILABLE:
        pytest.skip("A supported MPS runtime is unavailable")
    grid = np.linspace(350.0, 1090.0, 55, dtype=np.float64)
    flux_np = np.full_like(grid, 1e-17, dtype=np.float64)
    xp = tg.simulate_spectra(grid, flux_np, band="bp", device="mps", output_correction=False)
    assert xp.device.type == "mps" and xp.dtype == torch.float32
    assert torch.isfinite(xp.coefficients[:, 0, :51]).all()

    df = pd.DataFrame({"source_id": np.array([1], dtype=np.int64), "flux": [flux_np]})
    out_df, _ = tg.simulate(df, grid, band="bp", device="mps")
    assert np.isfinite(np.stack(out_df["bp_coefficients"])).all()
