"""Forward simulation with the released Gaia DR4 instrument-model ensembles.

Model tables derive from GaiaXPy (Gaia DPAC CU5/DPCI, BSD 3-Clause).
The batched implementation is differentiable in the sampled energy flux.
"""

from __future__ import annotations

import gzip
import io
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from . import _assets
from ._tensor import as_tensor, resolve_dtype
from .io import _parse_votable_cell_array, _read_votable_xml
from .spectrum import XPSpectra, pack_correlations
from .writers import write_output

_BANDS = ("bp", "rp")
_MODEL_CHUNK = 16


def _rebin_photons(sampling: Tensor, flux: Tensor, wavelength: Tensor) -> Tensor:
    """Integrate the linearly interpolated photon density in each 1 nm model bin."""
    edges = torch.cat((wavelength - 0.5, wavelength[-1:] + 0.5))
    points = torch.cat((sampling, edges)).sort().values
    after = torch.searchsorted(sampling, points).clamp(1, sampling.numel() - 1)
    fraction = (points - sampling[after - 1]) / (sampling[after] - sampling[after - 1])
    photons = flux * (sampling / _assets.HC)
    density = photons[:, after - 1] * (1 - fraction) + photons[:, after] * fraction
    # Zero out-of-range vertices (including the resulting boundary trapezoid to
    # the enclosing bin edge) to match GaiaXPy 3.0.0's FluxRebinner
    # (scipy.interpolate.interp1d(..., fill_value=0.0) + trapezoid).
    density = torch.where((points >= sampling[0]) & (points <= sampling[-1]), density, 0.0)
    widths = torch.diff(points)
    areas = (density[:, :-1] + density[:, 1:]) * (0.5 * widths)
    # Each interval lies in a single bin because the union includes every bin edge.
    bins = torch.searchsorted(edges, points[:-1], right=True) - 1
    valid = (bins >= 0) & (bins < wavelength.numel())
    bins = bins.clamp(0, wavelength.numel() - 1)
    return flux.new_zeros((flux.shape[0], wavelength.numel())).index_add(
        1, bins, torch.where(valid, areas, 0.0)
    )


def _lsf_core(offset: Tensor, coefficients: Tensor, beta: Tensor) -> Tensor:
    """Evaluate the sum of adjacent quartic B-splines on the half-pixel knot grid."""
    active = offset.abs() < beta
    u = 2 * (torch.where(active, offset, 0.0) + beta + 2.5)
    left = (u - 0.5).round().long()
    t = u - left
    # On a uniform knot span the six overlapping quartics have denominator 24.
    t2 = t.square()
    t4 = t2.square()
    weights = (
        (1 - t).square().square(),
        12 - 16 * t + t2 * (8 * t - 3 * t2),
        22 + t2 * (2 * t2 - 12),
        12 + 16 * t + t2 * (2 * t2 - 8 * t),
        1 + t * (4 + t * (6 + t * (4 - 3 * t))),
        t4,
    )
    coefficients = coefficients.transpose(-2, -1)
    n = coefficients.shape[1]
    core = torch.zeros_like(offset)
    for step, weight in enumerate(weights, start=-5):
        index = left + step
        coeff = coefficients.gather(1, index.clamp(0, n - 1))
        core = core + torch.where((index >= 0) & (index < n), weight * coeff, 0.0)
    return torch.where(active, core / 24, 0.0)


def _kernel(model: dict[str, Tensor], members: slice, core_steps: Tensor) -> Tensor:
    """LSF and response for one chunk of instrument models, shaped [M, P, W]."""
    lsf = model["lsf_parameters"][members]
    wavelength = model["wavelength"]
    left = model["left_basis"]
    right = model["right_basis"]
    m = lsf.shape[0]
    distortion = lsf[:, :-3].clone().reshape(m, right.shape[1], left.shape[0])
    dl = (distortion.reshape(m * right.shape[1], left.shape[0]) @ left.contiguous()).reshape(
        m, right.shape[1], left.shape[1]
    )
    coeff = model["mean_lsf"] + (
        right.contiguous() @ dl.permute(1, 0, 2).contiguous().reshape(right.shape[1], -1)
    ).reshape(right.shape[0], m, left.shape[1]).transpose(0, 1)
    coeff = coeff / coeff.sum(-1, keepdim=True)

    dispersion = model["dispersion_parameters"][members]
    reciprocal = model["reciprocal_offset"]
    polynomial = dispersion[:, -1, None]
    for parameter in dispersion[:, 1:-1].T.flip(0):
        polynomial = polynomial * reciprocal + parameter[:, None]
    position = polynomial * model["nominal_position"] + (dispersion[:, 0, None] + 30)
    offset = model["pseudo"][None, :, None] - position[:, None, :]

    alpha, beta = model["tail_boundaries"]
    c0, c1, c2 = model["tail_constants"]
    distance = offset.abs()
    z = (distance - alpha).clamp_min(0)
    tails = torch.where(distance < beta, z**3 * (c0 + c1 * z), c2 / distance.clamp_min(beta) ** 2)
    wings = tails * torch.where(offset > 0, coeff[:, None, :, -2], coeff[:, None, :, -1])
    # Only the rows near the dispersed position can contribute the spline core.
    pitch = 0.5  # The released models use the half-pixel projection grid.
    first = ((position - beta) / pitch).floor().long()
    rows = first[:, None, :] + core_steps[None, :, None]
    core = _lsf_core(rows * pitch - position[:, None, :], coeff[..., :-2], beta)
    valid_rows = (rows >= 0) & (rows < offset.shape[1])
    spread = wings.scatter_add(
        1, rows.clamp(0, offset.shape[1] - 1), torch.where(valid_rows, core, 0.0)
    )
    scale = wavelength * lsf[:, -2, None] + lsf[:, -3, None]
    sigma = lsf[:, -1, None, None]
    gaussian = torch.exp(-0.5 * (offset / sigma).square()) / (math.sqrt(2 * math.pi) * sigma)
    spread = (spread + gaussian * scale[:, None]) / (1 + scale[:, None])
    return spread * model["response"][members, None, :] * model["correction"][None, :, None]


def _chunk_statistics(
    photons: Tensor, model: dict[str, Tensor], members: slice, core_steps: Tensor
) -> tuple[Tensor, Tensor]:
    kernel = _kernel(model, members, core_steps)
    m, p, w = kernel.shape
    projection = model["projection"]
    projected = (kernel.reshape(m * p, w) @ photons.T.contiguous()).reshape(m, p, -1)
    coefficients = (
        (projection.contiguous() @ projected.permute(1, 0, 2).contiguous().reshape(p, -1))
        .reshape(projection.shape[0], m, -1)
        .permute(2, 1, 0)
    )
    mean = coefficients.mean(dim=1)
    centered = coefficients - mean[:, None, :]
    return mean, torch.bmm(centered.transpose(-1, -2).contiguous(), centered.contiguous())


def _band_statistics(sampling: Tensor, flux: Tensor, band: str) -> tuple[Tensor, Tensor]:
    arrays = _assets._npz("dr4", "simulator.npz")
    model = {
        name.split("/", 1)[1]: _assets.tensor(
            "simulator", name, device=flux.device, dtype=flux.dtype, release="dr4"
        )
        for name in arrays
        if name.startswith(f"{band}/")
    }
    photons = _rebin_photons(sampling, flux, model["wavelength"])
    n_core = int(4 * arrays[f"{band}/tail_boundaries"][1]) + 2
    core_steps = torch.arange(n_core, device=flux.device)
    count = 0
    mean = scatter = None
    ensemble_size = len(model["response"])
    differentiable = torch.is_grad_enabled() and photons.requires_grad
    for start in range(0, ensemble_size, _MODEL_CHUNK):
        stop = min(start + _MODEL_CHUNK, ensemble_size)
        members = slice(start, stop)
        group_size = stop - start
        if differentiable:
            # Each model response is large. Recompute it in backward to avoid
            # saving a response matrix for every ensemble member.
            group_mean, group_scatter = checkpoint(
                _chunk_statistics, photons, model, members, core_steps,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            group_mean, group_scatter = _chunk_statistics(photons, model, members, core_steps)
        if count == 0:
            mean, scatter = group_mean, group_scatter
        else:
            delta = group_mean - mean
            cross = delta.unsqueeze(-1) * delta.unsqueeze(-2)
            scatter = scatter + group_scatter + cross * (count * group_size / (count + group_size))
            mean = mean + delta * (group_size / (count + group_size))
        count += group_size
    return mean, scatter / (count - 1)


def simulate_spectra(
    sampling,
    flux,
    *,
    source_id=None,
    band: str | None = None,
    device=None,
    dtype: torch.dtype | None = None,
    output_correction: bool = True,
) -> XPSpectra:
    """Simulate archive-style DR4 coefficients from energy flux (W m⁻² nm⁻¹).

    The wavelength grid is in nm and shared by all rows of `flux`. Uses the full
    1,000-member ensemble per selected band and its unbiased sample covariance.
    The returned BP and RP bands are padded to the same width.
    """
    names = _BANDS if band is None else (band.lower(),)
    if not all(name in _BANDS for name in names):
        raise ValueError("band must be 'bp', 'rp', or None")
    if isinstance(flux, Tensor):
        if flux.is_complex():
            raise ValueError("flux must contain real numbers")
        target_device = torch.device(device) if device is not None else flux.device
    else:
        flux_arr = np.asarray(flux)
        if np.iscomplexobj(flux_arr):
            raise ValueError("flux must contain real numbers")
        target_device = torch.device(device) if device is not None else torch.device("cpu")
    target_dtype = resolve_dtype(target_device, dtype)
    flux = as_tensor(flux, device=target_device, dtype=target_dtype)
    sampling = as_tensor(sampling, device=target_device, dtype=target_dtype)
    if (
        sampling.ndim != 1
        or sampling.numel() < 2
        or not bool(torch.all(torch.diff(sampling) > 0))
        or not bool((sampling[0] >= 299.999) & (sampling[-1] <= 1200.001))
    ):
        raise ValueError(
            "sampling must contain at least two strictly increasing wavelengths in [300, 1200] nm"
        )
    if flux.ndim == 1:
        flux = flux.unsqueeze(0)
    if flux.ndim != 2 or not len(flux) or flux.shape[1] != sampling.numel():
        raise ValueError("provide one nonempty 1D flux array per source matching sampling")

    batch_size = len(flux)
    sid = (
        torch.arange(batch_size, device=flux.device)
        if source_id is None
        else torch.as_tensor(source_id, device=flux.device, dtype=torch.int64)
    )
    if sid.shape != (batch_size,) or sid.unique().numel() != batch_size:
        raise ValueError("provide one unique source_id per spectrum")

    widths = _assets.n_bases_for_release(release="dr4")
    n_max = max(widths)
    packed_max = n_max * (n_max - 1) // 2
    coefficients, errors, correlations = [], [], []
    for name, n in zip(_BANDS, widths):
        if name in names:
            mean, covariance = _band_statistics(sampling, flux, name)
            error = covariance.diagonal(dim1=-1, dim2=-2).clamp_min(0.0).sqrt()
            packed = pack_correlations(covariance)
            coefficients.append(pad(mean, (0, n_max - n)))
            errors.append(pad(error, (0, n_max - n)))
            correlations.append(pad(packed, (0, packed_max - packed.shape[-1])))
        else:
            coefficients.append(flux.new_full((batch_size, n_max), torch.nan))
            errors.append(flux.new_full((batch_size, n_max), torch.nan))
            correlations.append(flux.new_full((batch_size, packed_max), torch.nan))
    coeff = torch.stack(coefficients, dim=1)
    if output_correction:
        from ._correction import correct_coefficients

        coeff = correct_coefficients(coeff, "dr4", inverse=True)
    present_widths = [width if name in names else 0 for name, width in zip(_BANDS, widths)]
    parameters = sid.new_tensor(present_widths).expand(batch_size, -1)
    standard_deviation = torch.where(parameters > 0, flux.new_tensor(1.0), torch.nan)
    return XPSpectra(
        coefficients=coeff,
        errors=torch.stack(errors, dim=1),
        correlations=torch.stack(correlations, dim=1),
        standard_deviation=standard_deviation,
        source_id=sid,
        n_parameters=parameters,
        release="dr4",
        input_corrected=not output_correction,
    )


def _read_flux_file(path: Path):
    """Read file formats supported by the public simulator."""
    import pandas as pd

    raw = path.read_bytes()
    name = path.name.lower()
    if name.endswith(".zip"):
        with ZipFile(io.BytesIO(raw)) as archive:
            members = [member for member in archive.namelist() if not member.endswith("/")]
            if len(members) != 1:
                raise ValueError("a simulator ZIP input must contain exactly one table")
            name = members[0].lower()
            raw = archive.read(members[0])
    if name.endswith(".gz"):
        name = name.removesuffix(".gz")
        raw = gzip.decompress(raw)
    fmt = Path(name).suffix.removeprefix(".")
    if fmt in {"csv", "ecsv"}:
        return pd.read_csv(io.BytesIO(raw), comment="#"), fmt
    if fmt == "parquet":
        return pd.read_parquet(io.BytesIO(raw)), fmt
    if fmt == "avro":
        from fastavro import reader

        return pd.DataFrame(reader(io.BytesIO(raw))), fmt
    if fmt in {"xml", "vot", "votable"}:
        columns, _, rows, binary = _read_votable_xml(raw)
        if not binary:
            source_id, flux = columns.index("source_id"), columns.index("flux")
            return pd.DataFrame(
                {
                    "source_id": [int(row[source_id]) for row in rows],
                    "flux": [_parse_votable_cell_array(row[flux]) for row in rows],
                }
            ), "xml"
        from astropy.io.votable import parse_single_table

        table = parse_single_table(io.BytesIO(raw)).to_table()
    elif fmt in {"fit", "fits"}:
        import torchfits

        with NamedTemporaryFile(suffix=".fits") as temporary:
            temporary.write(raw)
            temporary.flush()
            return torchfits.table.read(temporary.name, hdu=1).to_pandas(), "fits"
    else:
        raise ValueError(f"unsupported simulator input format: {fmt!r}")
    return pd.DataFrame({key: list(table[key]) for key in ("source_id", "flux")}), fmt


def simulate(
    input_object,
    sampling,
    band: str | None = None,
    output_path: str | Path = ".",
    output_file: str = "simulator_output",
    output_format: str | None = None,
    save_file: bool = False,
    release: str = "dr4",
    *,
    disable_info: bool = True,
    overwrite: bool = True,
    device=None,
    dtype: torch.dtype | None = None,
):
    """Simulate DR4 XP coefficients from a table with source_id and sampled energy flux."""
    import pandas as pd

    del disable_info
    if str(release).lower() != "dr4":
        raise ValueError("the simulator is only implemented for DR4 data")
    fmt = "csv"
    if isinstance(input_object, pd.Series):
        frame = input_object.to_frame().T
    elif isinstance(input_object, pd.DataFrame):
        frame = input_object
    elif isinstance(input_object, (str, Path)):
        if str(input_object).lstrip().lower().startswith("select"):
            raise ValueError("simulate does not support Archive inputs")
        frame, fmt = _read_flux_file(Path(input_object))
    else:
        raise TypeError("simulate requires a DataFrame, Series or a local table file")
    grid = np.asarray(sampling)
    spectra = [
        _parse_votable_cell_array(value) if isinstance(value, str) else np.asarray(value)
        for value in frame["flux"]
    ]
    if not spectra or any(values.shape != (grid.size,) for values in spectra):
        raise ValueError("each flux array must be one-dimensional and the same length as sampling")
    if any(values.dtype.kind not in "iuf" for values in spectra):
        raise ValueError("flux must contain real numbers")
    xp = simulate_spectra(
        grid,
        np.stack(spectra),
        source_id=frame["source_id"].to_numpy(dtype=np.int64, copy=True),
        band=band,
        device=device,
        dtype=dtype,
    )
    names = _BANDS if band is None else (band.lower(),)
    widths = _assets.n_bases_for_release(release="dr4")
    data = {"source_id": xp.source_id.cpu().numpy()}
    for name in names:
        index = _BANDS.index(name)
        data[f"{name}_n_parameters"] = widths[index]
        data[f"{name}_standard_deviation"] = 1.0
    for name in names:
        index = _BANDS.index(name)
        data[f"{name}_coefficients"] = list(
            xp.coefficients[:, index, : widths[index]].detach().cpu().numpy()
        )
    for name in names:
        index = _BANDS.index(name)
        width = widths[index]
        n_corr = width * (width - 1) // 2
        data[f"{name}_coefficient_errors"] = list(
            xp.errors[:, index, :width].detach().cpu().numpy()
        )
        data[f"{name}_coefficient_correlations"] = list(
            xp.correlations[:, index, :n_corr].detach().cpu().numpy()
        )
    df = pd.DataFrame(data)
    df.attrs["data_type"] = "XpContinuousSpectrum"
    df.attrs["data_release"] = "DR4"
    df.attrs["simulation"] = _assets._json("dr4", "simulator.json")
    if save_file:
        write_output(
            df,
            output_path=output_path,
            output_file=output_file,
            output_format=output_format or fmt,
            sampling=grid,
            overwrite=overwrite,
        )
    return df, grid
