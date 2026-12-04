"""Exercise the bundled DR4 mean models against GaiaXPy 3.0."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import DEVICES, planck

import torchgaiaxp as tg
from torchgaiaxp._correction import correct_coefficients
from torchgaiaxp.io import from_dataframe

gaiaxpy = pytest.importorskip("gaiaxpy")


@pytest.fixture(scope="module")
def dr4_frame():
    rows = []
    model = tg.XPSpectra.fit(planck(6500) * 1000.0, release="dr4")
    coefficients = model.coefficients[0].numpy()
    for i, scale in enumerate([1.0, 1e-3, 30.0, 1.0, 1.0]):
        row = {"source_id": 2000 + i, "solution_id": 4545785689505005569}
        for k, (band, width) in enumerate((("bp", 51), ("rp", 55))):
            c = coefficients[k, :width] * scale
            r, j = np.tril_indices(width, -1)
            present = i != 3 + k
            columns = {
                "coefficients": c,
                "coefficient_errors": np.maximum(0.005 * np.abs(c), 0.01),
                "coefficient_correlations": 0.18 ** (r - j),
                "n_parameters": width,
                "standard_deviation": (0.83, 1.41)[k],
                "n_relevant_bases": 18,
            }
            row.update({f"{band}_{name}": value if present else np.nan for name, value in columns.items()})
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("device", DEVICES)
def test_dr4_tensor_input_keeps_dtype_and_device(dr4_frame, device):
    batch = from_dataframe(dr4_frame)
    tensors = batch.tensors(device=device, dtype=torch.float32)
    xp = tg.XPSpectra.from_batch(SimpleNamespace(**tensors), device=device, dtype=torch.float32)
    assert xp.release == "dr4"
    assert xp.coefficients is tensors["coefficients"]
    for actual, expected in (
        (tg.calibrate(xp), xp.calibrate()),
        (tg.convert(xp), xp.convert()),
        (tg.generate(xp, "DR4_SDSS_Std")["DR4_SDSS_Std"], xp.generate("DR4_SDSS_Std")["DR4_SDSS_Std"]),
    ):
        torch.testing.assert_close(actual["flux"], expected["flux"], equal_nan=True)


def test_dr4_coefficient_correction_validates_both_bands(dr4_frame):
    xp = tg.XPSpectra.from_dataframe(dr4_frame)[:2]
    coefficients = xp.coefficients.clone()
    # An interior BP edge is shared by two bins and is ambiguous.
    edges = tg._assets.tensor("instrument", "input_correction/bp/max", release="dr4")
    coefficients[0, 0, 0] = edges[0]
    coefficients[0, 1, 0] = torch.inf
    with pytest.raises(ValueError, match="ambiguous for bp"):
        correct_coefficients(coefficients, "dr4")
    coefficients[0, 0, 0] = xp.coefficients[0, 0, 0]
    with pytest.raises(ValueError, match="rp first coefficient must be finite"):
        correct_coefficients(coefficients, "dr4")


def test_dr4_forward_correction_matches_gaiaxpy_tables():
    from gaiaxpy.input_reader import input_correction as reference

    tables = reference.prepare_corrections()
    rows = max(len(table["corr"]) for table in tables.values()) + 3
    coefficients = np.zeros((rows, 2, 55))
    expected = coefficients.copy()
    for index, band in enumerate(("bp", "rp")):
        table = tables[band]
        width = table["corr"].shape[1]
        centres = (table["mag_min"] + table["mag_max"]) / 2
        coordinates = np.resize(centres, rows)
        coordinates[-3:-1] = table["lower_bound"] - 1, table["upper_bound"] + 1
        coefficients[:, index, :width] = np.arange(width) / 200
        coefficients[:, index, 0] = coordinates
        for i in range(rows - 1):
            expected[i, index, :width] = reference.correct_coefficients(
                coefficients[i, index, :width], table, band
            )
    coefficients[-1] = expected[-1] = np.nan
    actual = correct_coefficients(torch.from_numpy(coefficients), "dr4")
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize(
    "basis_type,custom,with_correlation,input_correction",
    [
        ("basic", False, False, True),
        ("basic", True, True, False),
        ("smooth", True, True, True),
        ("value_added", True, False, True),
    ],
)
def test_calibrate_dr4(dr4_frame, basis_type, custom, with_correlation, input_correction):
    sampling = np.sort(np.r_[np.linspace(330, 1050, 43), [634, 638, 642]]) if custom else None
    xp = tg.XPSpectra.from_dataframe(dr4_frame)
    assert xp.release == "dr4"
    options = {
        "sampling": sampling,
        "basis_type": basis_type,
        "with_correlation": with_correlation,
        "input_correction": input_correction,
    }
    ref, grid = gaiaxpy.calibrate(dr4_frame, save_file=False, disable_info=True, **options)
    out = xp.calibrate(**options)
    np.testing.assert_array_equal(out["wavelength"].numpy(), grid)
    for i, row in ref.iterrows():
        for key in ("flux", "flux_error"):
            expected = row[key]
            np.testing.assert_allclose(
                out[key][i].numpy(), expected, rtol=1e-7, atol=1e-10 * np.nanmax(np.abs(expected))
            )
        if with_correlation:
            np.testing.assert_allclose(
                tg.pack_correlations(out["covariance"][i]).numpy(), row["correlation"],
                rtol=1e-5, atol=1e-8,
            )


def test_convert_dr4_truncated_with_correlations(dr4_frame):
    sampling = np.linspace(-10, 70, 71)
    ref, grid = gaiaxpy.convert(
        dr4_frame, sampling=sampling, truncation=True, with_correlation=True,
        save_file=False, disable_info=True,
    )
    xp = tg.XPSpectra.from_dataframe(dr4_frame, truncation=True)
    out = xp.convert(sampling, with_correlation=True)
    table, _ = tg.convert(dr4_frame, sampling, truncation=True, with_correlation=True)
    assert table.columns.tolist() == ref.columns.tolist()
    assert table.attrs["torchgaiaxp_metadata"]["calibration_reference_version"] == "3.0.0"
    np.testing.assert_array_equal(table["standard_deviation"], ref["standard_deviation"])
    np.testing.assert_array_equal(out["pseudo_wavelength"].numpy(), grid)
    for index, row in ref.iterrows():
        idx = (int(row["source_id"]) - 2000, int(row["xp"].lower() == "rp"))
        if not isinstance(row["flux"], np.ndarray):
            assert torch.isnan(out["flux"][idx]).all()
            assert table.loc[index, "flux"] is None
            assert table.loc[index, "correlation"] is None
            continue
        np.testing.assert_allclose(out["flux"][idx].numpy(), row["flux"], rtol=1e-9, atol=1e-8)
        np.testing.assert_allclose(out["flux_error"][idx].numpy(), row["flux_error"], rtol=1e-6)
        np.testing.assert_allclose(
            tg.pack_correlations(out["covariance"][idx]).numpy(), row["correlation"],
            rtol=1e-5, atol=1e-8,
        )
        np.testing.assert_allclose(table.loc[index, "correlation"], row["correlation"], rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("version", [None, "c5ppv200", "c5ppv221"])
def test_generate_dr4(dr4_frame, version):
    from gaiaxpy.generator.generator import _generate

    names = tg.systems("dr4") if version != "c5ppv200" else ["DR4_Gaia_Vega", "DR4_SDSS", "DR4_SDSS_Std"]
    members = [getattr(gaiaxpy.PhotometricSystem, name) for name in names]
    options = {"error_correction": version is not None}
    upstream_options = {} if version is None else {"_c5ppv_version": version}
    generate_reference = gaiaxpy.generate if version is None else _generate

    def upstream(selection):
        return generate_reference(
            dr4_frame, selection, save_file=False, disable_info=True, **options, **upstream_options,
        )

    if options["error_correction"] and "DR4_SDSS_VA" in names:
        # GaiaXPy's prefix-based correction also selects SDSS_VA when SDSS and
        # SDSS_VA are both requested. Compute the uncorrected VA reference alone.
        va = gaiaxpy.PhotometricSystem.DR4_SDSS_VA
        reference = upstream([member for member in members if member != va])
        va_reference = upstream([va]).drop(columns="source_id")
        reference = pd.concat([reference, va_reference], axis=1)
    else:
        reference = upstream(members)
    output = tg.generate(dr4_frame, names, c5ppv_version=version, **options)
    finite_standardised = False
    for member in members:
        label = member.get_system_full_label()
        for band in member.get_bands():
            for value in ("flux", "mag", "flux_error"):
                column = f"{label}_{value}_{band}"
                np.testing.assert_allclose(output[column], reference[column], rtol=1e-7, atol=0.0)
            within = f"{label}_within_range_{band}"
            if within in reference:
                np.testing.assert_array_equal(output[within], reference[within])
                finite_standardised |= bool(output[within].any())
    assert finite_standardised


def test_grouped_photometry_float32_and_inference_cache(dr4_frame, monkeypatch):
    from dataclasses import replace

    from torchgaiaxp import spectrum

    monkeypatch.setattr(spectrum, "_TRIL_CACHE", {})
    names = ["DR4_SDSS", "DR4_JKC", "DR4_Gaia_Vega"]
    xp = tg.XPSpectra.from_dataframe(dr4_frame.iloc[:2], dtype=torch.float32)
    with torch.inference_mode():
        joint = xp.generate(names)
        for name in names:
            single = xp.generate(name)[name]
            for key in ("flux", "flux_error", "mag"):
                torch.testing.assert_close(joint[name][key], single[key], rtol=1e-4, atol=0.0)

    errors = xp.errors.clone().requires_grad_()
    result = replace(xp, errors=errors).generate(names)
    # SDSS flux errors are in W m^-2 Hz^-1 and need a scale for a float32 loss.
    (1e30 * result["DR4_SDSS"]["flux_error"]).sum().backward()
    assert torch.isfinite(errors.grad).all() and errors.grad.abs().max() > 0


def test_dr4_continuous_calibration_and_float32_errors(dr4_frame, tmp_path):
    from torchgaiaxp.io import from_dataframe, read_xp, to_dataframe, to_parquet

    wl = torch.linspace(360.0, 1000.0, 91, dtype=torch.float64)
    xp = tg.XPSpectra.from_dataframe(dr4_frame.iloc[:1])
    out = xp.calibrate(wl)
    torch.testing.assert_close(xp(wl), out["flux"], rtol=1e-10, atol=0.0)
    assert (out["flux"] != xp.calibrate(wl, input_correction=False)["flux"]).any()

    fitted = tg.XPSpectra.fit(planck(6000), release="dr4")
    expected = fitted.calibrate(wl, input_correction=False)["flux"]
    torch.testing.assert_close(fitted(wl), expected, rtol=1e-10, atol=0.0)
    torch.testing.assert_close(fitted.calibrate(wl)["flux"], expected, rtol=1e-10, atol=0.0)
    batch = from_dataframe(to_dataframe(fitted))
    assert batch.n_parameters.tolist() == [[51, 55]]
    path = to_parquet(batch, tmp_path / "fitted.parquet")
    round_trip = tg.XPSpectra.from_batch(read_xp(path))
    assert round_trip.input_corrected
    torch.testing.assert_close(round_trip(wl), expected, rtol=1e-10, atol=0.0)

    system = "DR4_SDSS"
    ref = xp.generate(system)[system]["flux_error"]
    low_precision = xp.to(dtype=torch.float32)
    got = low_precision.generate(system)[system]["flux_error"].double()
    assert bool((got > 0).all())
    torch.testing.assert_close(got, ref, rtol=2e-5, atol=0.0)
    got = low_precision.calibrate(wl)["flux_error"].double()
    torch.testing.assert_close(got, out["flux_error"], rtol=5e-4, atol=0.0)


def test_dr4_dispersion_and_one_missing_band(dr4_frame):
    for band in ("bp", "rp"):
        grid = np.linspace(*gaiaxpy.wl_range(band, "dr4"), 21)
        pwl = gaiaxpy.wl_to_pwl(band, grid, "dr4")
        np.testing.assert_allclose(tg.wl_to_pwl(band, grid, release="dr4"), pwl, rtol=1e-12)
        np.testing.assert_allclose(tg.pwl_to_wl(band, pwl, release="dr4"), grid, rtol=1e-12)
        with pytest.raises(ValueError, match="outside.*DR4 dispersion range"):
            tg.wl_to_pwl(band, 10.0, release="dr4")

    bp_only = tg.XPSpectra.from_dataframe(dr4_frame.iloc[[4]])
    assert bp_only.coefficients.shape[-1] == 55
    assert bp_only.present.tolist() == [[True, False]]
    assert bp_only.inverse_covariance("bp").shape == (1, 51, 51)
    finite = bp_only.calibrate(np.array([550.0, 750.0]))["flux"].isfinite()
    assert finite.tolist() == [[True, False]]


def test_dr4_dense_correlation_ignores_padded_and_missing_subspaces():
    coefficients = torch.ones((1, 2, 55), dtype=torch.float64)
    coefficients[:, 0, 51:] = 0.0
    coefficients[:, 1] = torch.nan
    errors = torch.full_like(coefficients, 0.5)
    errors[:, 0, 51:] = 0.0
    errors[:, 1] = torch.nan
    correlations = torch.full((1, 2, 55, 55), torch.nan, dtype=coefficients.dtype)
    correlations[:, 0] = 0.0
    correlations[:, 0, :51, :51] = torch.eye(51, dtype=coefficients.dtype)
    xp = tg.XPSpectra(coefficients, errors, correlations, release="dr4")
    wl = torch.tensor([430.0, 531.0, 638.0, 661.0], dtype=coefficients.dtype)
    uncorrelated = xp.calibrate(wl)["flux_error"]
    correlated = xp.calibrate(wl, with_correlation=True)["flux_error"]
    assert torch.isfinite(uncorrelated[0, :3]).all()
    torch.testing.assert_close(correlated, uncorrelated, rtol=1e-12, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("method", ["calibrate", "convert"])
def test_dr4_project_covariance_when_catalogue_rounding_prevents_cholesky(method):
    # A valid rank-deficient correlation block can become indefinite after
    # rounding the published correlations, while sampled variances remain positive.
    n = 55
    c = torch.ones((2, 2, n), dtype=torch.float64)
    e = torch.linspace(0.8, 1.2, n, dtype=c.dtype).expand_as(c).clone()
    e[:, 0, 51:] = 0.0
    correlations = torch.eye(n, dtype=c.dtype).expand(2, 2, n, n).clone()
    correlations[1, 0, :3, :3] = torch.tensor(
        [[1.0, 0.75, 0.75], [0.75, 1.0, 0.1249999], [0.75, 0.1249999, 1.0]], dtype=c.dtype
    )
    assert torch.linalg.eigvalsh(correlations[1, 0]).min() < 0
    xp = tg.XPSpectra(c, e, correlations, release="dr4")
    if method == "calibrate":
        grid = torch.linspace(380.0, 980.0, 32, dtype=c.dtype)
        design = tg.XPDesign.absolute(grid, release="dr4")
        basis = (design.design * design.merge[..., None]).numpy()
    else:
        grid = torch.linspace(5.0, 55.0, 32, dtype=c.dtype)
        design = tg.XPDesign.internal(grid, release="dr4")
        basis = design.design.numpy()
    weighted = basis * e.numpy()[:, :, None, :]
    expected = (weighted @ correlations.numpy()) @ weighted.swapaxes(-1, -2)
    if method == "calibrate":
        expected = expected.sum(axis=1)
    run = getattr(xp, method)
    out = run(grid, with_correlation=True)
    np.testing.assert_allclose(out["covariance"].numpy(), expected, rtol=1e-9, atol=1e-12 * abs(expected).max())
    np.testing.assert_allclose(
        out["flux_error"].numpy(), np.sqrt(np.diagonal(expected, axis1=-2, axis2=-1)),
        rtol=1e-9,
    )
    assert torch.isnan(run(grid, with_correlation="factor")["flux_error"][1]).any()


def test_custom_dr4_filter_versions_keep_polynomial_standardisation(dr4_frame, tmp_path):
    import yaml

    from torchgaiaxp import _assets

    name = "DR4_SDSS_Std"
    design = tg.XPDesign.photometric(name, release="dr4")
    info = _assets.systems_meta("dr4")[name]
    config = {
        "bands": {"values": list(design.bands)},
        "zeropoints": _assets.system_array(f"{name}/zero_points", "dr4").tolist(),
        "fluxBias": _assets.system_array(f"{name}/offsets", "dr4").tolist(),
        "XpMerge": {
            f"{band}Weights": design.merge[index].tolist()
            for index, band in enumerate(("bp", "rp"))
        },
        "XpSampling": {
            f"{band}SampledBases": {
                "dimension": width, "values": design.design[index, :, :width].flatten().tolist(),
            }
            for index, (band, width) in enumerate((("bp", 51), ("rp", 55)))
        },
        "polynomialStandardisation": {"bands": info["polynomial_standardisation"]},
    }
    for version in ("v1", "v2-beta"):
        (tmp_path / f"Example-Std.gaiaxpy_dr4_{version}.yaml").write_text(
            yaml.safe_dump({"config": config}), encoding="utf-8"
        )
    try:
        custom = tg.load_additional_systems(tmp_path)
        assert custom == ["USER_DR4_Example_Std_v1", "USER_DR4_Example_Std_v2_beta"]
        assert set(custom).issubset(tg.systems("dr4"))
        assert not set(custom).intersection(tg.systems("dr3"))
        xp = tg.XPSpectra.from_dataframe(dr4_frame)
        results = xp.generate([name, *custom])
        for system in custom:
            for key in ("flux", "mag", "flux_error"):
                torch.testing.assert_close(results[name][key], results[system][key], equal_nan=True)
            for band, flags in results[name]["within_range"].items():
                assert torch.equal(flags, results[system]["within_range"][band])
    finally:
        tg.remove_additional_systems()
