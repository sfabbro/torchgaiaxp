"""Synthetic photometry: GaiaXPy ``generate``, colour equations, and error correction.

For each system: band fluxes ``sum_b w_b D_b c_b`` (W m^-2 Hz^-1 for AB-like
systems, W m^-2 nm^-1 for Vega-like ones, as GaiaXPy), errors from the
coefficient covariance, magnitudes ``-2.5 log10(f) + zp`` (NaN for f <= 0).
Then, as GaiaXPy does, in order:

1. standardised systems (``*_Std``): flux + offset, error x |(f + off) / f|;
2. colour equations (e.g. DR3_JKC_Std U from B-V, DR3_SDSS_Std u from g-i):
   polynomial inside the colour range, linear extrapolation outside, error
   propagated through the polynomial's derivative;
3. optional error correction (Montegriffo et al. 2023): flux errors scaled by
   factors tabulated in Gaia Vega G.

Photometry needs both bands: a source with one band missing is NaN, as in
GaiaXPy.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterable
from dataclasses import replace
from functools import cache, lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from . import _assets
from ._tensor import move_tensor
from .design import XPDesign, _filter_dtype, _filter_peak

LN10 = math.log(10.0)
_GROUP_PLAN_BYTE_LIMIT = 10 * (1 << 20)
_USER_SYSTEMS: dict[str, tuple[XPDesign, dict]] = {}
_FILTER_NAME_RE = re.compile(
    r"(?P<name>[a-zA-Z0-9_-]+)\.gaiaxpy_(?P<release>dr\d+)_(?P<version>[a-zA-Z0-9-]+)\.(?:xml|ya?ml)",
    re.IGNORECASE,
)


class _PhotometricSystemMember(Protocol):
    def get_system_name(self) -> str: ...


_System = str | _PhotometricSystemMember


def _system_name(system: _System) -> str:
    if isinstance(system, str):
        return system
    get_name = getattr(system, "get_system_name", None)
    if callable(get_name):
        name = get_name()
        if isinstance(name, str):
            return name
    raise TypeError("expected a photometric system name or GaiaXPy PhotometricSystem member")


def systems(release: str | None = None) -> list[str]:
    """Available photometric system names (GaiaXPy ``PhotometricSystem``)."""
    releases = (_assets.parse_release(release),) if release is not None else _assets.available_releases()
    names = [
        k
        for rel in releases
        for k in _assets.systems_meta(rel)
        if not k.startswith("_")
    ]
    names.extend(name for name, (_, info) in _USER_SYSTEMS.items() if info["release"] in releases)
    return sorted(names)


def load_additional_systems(
    path: str | Path,
    *,
    release: str = _assets.DEFAULT_RELEASE,
) -> list[str]:
    """Load custom GaiaXPy filter file(s) (XML or YAML) into the system registry."""
    rel = _assets.parse_release(release)
    p = Path(path)
    files = [p] if p.is_file() else sorted(
        f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in (".xml", ".yaml", ".yml")
    )
    if not files:
        raise ValueError(f"No filter files found at {p}")
    loaded = {}
    for f in files:
        m = _FILTER_NAME_RE.fullmatch(f.name)
        file_release = _assets.parse_release(m.group("release")) if m else rel
        design, info = XPDesign.from_filter(f, release=file_release)
        if m:
            name = m.group("name").replace("-", "_")
            version = m.group("version").replace("-", "_")
            if version[0].isdigit():
                version = f"v{version}"
            key = f"USER_{file_release.upper()}_{name}_{version}"
            info["standardised"] = m.group("name").endswith("Std") or info["standardised"]
        else:
            key = f.stem
            info["standardised"] = key.endswith("Std") or info["standardised"]
        if key in loaded:
            raise ValueError(f"Duplicate photometric system {key!r} in {p}")
        info["release"] = file_release
        info["full_label"] = key
        info["label"] = key
        design.system = key
        loaded[key] = (design, info)
    _USER_SYSTEMS.update(loaded)
    return list(loaded)


def remove_additional_systems() -> None:
    """Clear all user-loaded additional photometric systems."""
    _USER_SYSTEMS.clear()


def _resolve_system(name: str, release: str | None):
    if name in _USER_SYSTEMS:
        design, info = _USER_SYSTEMS[name]
        return info["release"], name, design, info, True
    rel, canonical = _assets.resolve_system_name(name, release=release)
    info = _assets.systems_meta(rel)[canonical]
    return rel, canonical, None, info, False


def _build_group_builtin_designs(
    names: tuple[str, ...],
    release: str,
    device: torch.device,
    dtype: torch.dtype,
    c5ppv_version: str | None,
) -> tuple[XPDesign, tuple[XPDesign, Tensor] | None, tuple[int, ...]]:
    # These fixed designs can also be used by callers that require gradients.
    with torch.inference_mode(False):
        designs = [
            XPDesign._photometric(name, device, dtype, release=release, c5ppv_version=c5ppv_version)
            for name in names
        ]
        sizes = tuple(d.grid.numel() for d in designs)
        # The packed products belong to this plan and follow its cache lifetime.
        design = replace(designs[0], _cache_key=None)
        if len(designs) > 1:
            design = XPDesign(
                torch.arange(sum(sizes), dtype=dtype, device=device),
                torch.cat([d.design for d in designs], dim=-2),
                torch.cat([d.merge for d in designs], dim=-1),
                "photometric",
                release=release,
            )
        variance_basis = _normalised_basis(design) if dtype == torch.float32 else None
    return design, variance_basis, sizes


_cached_group_builtin_designs = lru_cache(maxsize=4)(_build_group_builtin_designs)
_assets.register_cache_clearer(_cached_group_builtin_designs.cache_clear)


def _group_builtin_designs(
    names: tuple[str, ...],
    release: str,
    device: torch.device,
    dtype: torch.dtype,
    c5ppv_version: str | None,
) -> tuple[XPDesign, tuple[XPDesign, Tensor] | None, tuple[int, ...]]:
    meta = _assets.systems_meta(release)
    n_passbands = sum(len(meta[name]["bands"]) for name in names)
    n_bases = max(_assets.n_bases_for_release(release=release))
    # Reserve the packed triangle even if the first call requests flux only.
    n_values = n_bases * (n_bases + 1) + 2 * n_bases + 3
    if dtype == torch.float32:
        n_values += 2 * n_bases + 1
    size = n_passbands * n_values * torch.finfo(dtype).bits // 8
    build = _cached_group_builtin_designs if size <= _GROUP_PLAN_BYTE_LIMIT else _build_group_builtin_designs
    return build(names, release, device, dtype, c5ppv_version)


def _normalised_basis(design: XPDesign) -> tuple[XPDesign, Tensor]:
    """Normalize each passband before squaring, using a scale shared by BP and RP."""
    peak = design.design.abs().amax(dim=(0, -1))
    scale = torch.where(peak > 0, peak, 1.0)
    key = design._cache_key
    if key is not None:
        key = (*key[:-2], "normalised", *key[-2:])
    values = design.design / scale[:, None]
    return replace(design, design=values, _cache_key=key, _packed=None), scale


def _normalised_errors(xp):
    """Keep squared float32 input errors in range without replacing unknown errors."""
    if xp.errors is None or xp.dtype != torch.float32:
        return xp, None
    masked = xp._masked_errors()
    peak = torch.where(torch.isfinite(masked), masked.abs(), 0.0).amax(dim=-1)
    scale = torch.where(peak > 0, peak, 1.0).detach()
    return replace(xp, errors=xp.errors / scale.unsqueeze(-1)), scale


def _raw(
    xp,
    design: XPDesign,
    packed_cov: Tensor | None,
    *,
    with_error: bool = True,
    variance_basis: tuple[XPDesign, Tensor] | None = None,
    error_scale: Tensor | None = None,
):
    des = design.to(xp.device, xp.dtype)
    flux_b = xp._band_fluxes(des)
    w = des.merge.unsqueeze(0)  # [1, 2, nb]
    flux = (w * flux_b).sum(1)
    both = xp.present.all(-1, keepdim=True)
    flux = torch.where(both, flux, torch.nan)
    if not with_error or xp.errors is None:
        return flux, None
    # Passband amplitudes span many orders of magnitude. Squaring normalized
    # design values keeps float32 variances away from both range limits.
    if variance_basis is None and xp.dtype == torch.float32:
        variance_basis = _normalised_basis(des)
    variance_design, basis_scale = (des, None) if variance_basis is None else variance_basis
    var_b = xp._band_variances(variance_design, packed_cov=packed_cov)
    # GaiaXPy: sqrt(w_bp^2 e_bp^2 + w_rp^2 e_rp^2) with per-band diagonal errors.
    if error_scale is not None:
        active = (w != 0) & (var_b != 0)
        w_scaled = torch.where(active, w.abs() * error_scale.unsqueeze(-1), 0.0)
        common = w_scaled.amax(dim=1, keepdim=True)
        safe_common = torch.where(common > 0, common, 1.0)
        rel_w = torch.where(active & (common > 0), w_scaled / safe_common, 0.0)
        error = (rel_w.square() * torch.where(w != 0, var_b, 0.0)).sum(1).sqrt() * common.squeeze(1)
    else:
        error = (w.square() * torch.where(w != 0, var_b, 0.0)).sum(1).sqrt()
    if basis_scale is not None:
        error = error * basis_scale
    return flux, torch.where(both, error, torch.nan)


def _mag(flux: Tensor, zp: Tensor) -> Tensor:
    positive = flux > 0
    safe = torch.where(positive, flux, 1.0)
    return torch.where(positive, -2.5 * torch.log10(safe) + zp, torch.nan)


def _poly(coeffs: list[float], x: Tensor) -> Tensor:
    out = torch.zeros_like(x)
    for c in coeffs:  # highest power first
        out = out * x + c
    return out


def _poly_deriv(coeffs: list[float], x: Tensor) -> Tensor:
    n = len(coeffs) - 1
    return _poly([c * (n - i) for i, c in enumerate(coeffs[:-1])], x)


def _colour_equation(result: dict, spec: dict, zp_map: dict[str, float]):
    bands = result["bands"]
    target = bands.index(spec["filter"])
    b0, b1 = spec["colour_index"].split("-")
    i0, i1 = bands.index(b0), bands.index(b1)
    flux, err, mag = result["flux"], result.get("flux_error"), result["mag"]
    colour = mag[..., i0] - mag[..., i1]
    low, high = min(spec["colour_range"]), max(spec["colour_range"])
    coeffs = spec["poly"]
    limit = colour.clamp(low, high)
    inside = (colour >= low) & (colour <= high)
    correction = torch.where(
        inside,
        _poly(coeffs, colour),
        _poly(coeffs, limit) + _poly_deriv(coeffs, limit) * (colour - limit),
    )
    corrected = mag[..., target] + correction
    out_flux = 10.0 ** (-0.4 * (corrected - zp_map[spec["filter"]]))
    result["mag"] = _set(mag, target, corrected)
    result["flux"] = _set(flux, target, out_flux)
    if err is not None:

        def mag_err(i):
            f_i = flux[..., i]
            safe = torch.where(f_i != 0, f_i, torch.ones_like(f_i))
            return torch.where(f_i != 0, 2.5 * err[..., i] / (safe * LN10), torch.nan)

        colour_err = torch.sqrt(mag_err(i0) ** 2 + mag_err(i1) ** 2)
        # GaiaXPy evaluates the derivative at the colour itself, even outside the range.
        corr_err = colour_err * _poly_deriv(coeffs, colour).abs()
        total = torch.sqrt(mag_err(target) ** 2 + corr_err**2)
        result["flux_error"] = _set(err, target, total * out_flux * LN10 / 2.5)


def _set(x: Tensor, index: int, value: Tensor) -> Tensor:
    x = x.clone()
    x[..., index] = value
    return x


def correction_factors(
    label: str,
    g_mag: Tensor,
    *,
    release: str = _assets.DEFAULT_RELEASE,
) -> Tensor:
    """Error-correction factors ``[B, nb]`` for a system label at Gaia G (Vega)."""
    rel = _assets.parse_release(release)
    kw = {"device": g_mag.device, "dtype": g_mag.dtype, "release": rel}
    lo = _assets.tensor("systems", f"correction/{label}/min", **kw)
    hi = _assets.tensor("systems", f"correction/{label}/max", **kw)
    factors = _assets.tensor("systems", f"correction/{label}/factors", **kw)
    centre = 0.5 * (lo + hi)
    row = torch.searchsorted(lo.contiguous(), g_mag.contiguous(), right=True) - 1
    row = row.clamp(0, lo.numel() - 1)
    f_row = factors[row]
    nxt = (row + 1).clamp(max=lo.numel() - 1)
    has_next = (row + 1 < lo.numel()) & (lo[nxt] == hi[row])
    t = ((g_mag - centre[row]) / (hi[row] - centre[row])).unsqueeze(-1)
    interp = f_row + t * (factors[nxt] - f_row)
    above = (g_mag > centre[row]) & (g_mag < hi[row]) & has_next
    out = torch.where(above.unsqueeze(-1), interp, f_row)
    out = torch.where((g_mag >= hi[-1]).unsqueeze(-1), factors[-1], out)
    out = torch.where((g_mag < lo[0]).unsqueeze(-1), factors[0], out)
    if rel == "dr4":
        return torch.where(torch.isnan(g_mag).unsqueeze(-1), factors[-1], out)
    return torch.where(torch.isfinite(g_mag).unsqueeze(-1), out, torch.nan)


def _maybe_apply_colour_equation(result: dict, s_rel: str, canonical: str, info: dict) -> None:
    meta = _assets.systems_meta(s_rel)
    full_label = info.get("full_label", info["label"])
    eq = meta.get("_colour_equations", {}).get(full_label)
    if eq is not None:
        zp_arr = _assets.system_array(f"{canonical}/zero_points", s_rel)
        zp_map = dict(zip(info["bands"], zp_arr.tolist()))
        _colour_equation(result, eq, zp_map)


@cache
def _compile_expression(expression: str):
    """Compile arithmetic and comparisons from a photometric filter configuration."""
    tree = ast.parse(expression, mode="eval")
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Load,
        ast.Constant, ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow,
        ast.USub, ast.UAdd, ast.BitAnd, ast.BitOr, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Eq, ast.NotEq,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise TypeError(f"Unsupported photometric expression: {expression!r}")
        if isinstance(node, ast.Name) and node.id not in ("bp_rp", "band_mag", "g_mag", "nan", "power"):
            raise ValueError(f"Unsupported photometric expression variable: {node.id!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id == "power"):
            raise ValueError("Only power() is supported in photometric expressions")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise TypeError("Photometric expressions require numeric constants")
    return compile(tree, "<photometric-filter>", "eval")


def _apply_polynomial_standardisation(
    result: dict, spec: dict, zero_points: Tensor, bp_rp: Tensor, g_mag: Tensor
) -> None:
    mag = result["mag"]
    error = result["flux_error"]
    out_device, out_dtype = mag.device, mag.dtype
    if out_dtype == torch.float32:
        # Published polynomials in G can cancel terms of order 10^4 magnitudes
        # when evaluating a millimagnitude correction.
        work_device = "cpu" if mag.device.type == "mps" else mag.device
        mag = move_tensor(mag, work_device, torch.float64)
    zero_points = move_tensor(zero_points, mag.device, mag.dtype)
    bp_rp = move_tensor(bp_rp, mag.device, mag.dtype)
    g_mag = move_tensor(g_mag, mag.device, mag.dtype)
    values = {"bp_rp": bp_rp, "g_mag": g_mag, "nan": math.nan, "power": torch.pow}
    magnitudes = []
    errors = []
    ranges = {}

    def evaluate(expression):
        return eval(_compile_expression(expression), {"__builtins__": {}}, values)

    for j, band in enumerate(result["bands"]):
        band_mag = mag[..., j]
        values["band_mag"] = band_mag
        band_spec = spec[band]
        rules = band_spec["correction"]
        if not rules:
            raise ValueError(f"No standardisation rules for {band!r}")
        default = next((rule["expression"] for rule in reversed(rules) if "condition" not in rule), "nan")
        updated = torch.broadcast_to(
            torch.as_tensor(evaluate(default), dtype=mag.dtype, device=mag.device), band_mag.shape
        )
        for rule in reversed(rules):
            condition = rule.get("condition")
            if condition is not None:
                updated = torch.where(evaluate(condition), evaluate(rule["expression"]), updated)

        range_spec = band_spec.get("range")
        if isinstance(range_spec, dict):
            range_spec = range_spec.get("condition")
        if range_spec:
            within = torch.broadcast_to(
                torch.as_tensor(evaluate(range_spec), dtype=torch.bool, device=mag.device),
                band_mag.shape,
            )
            ranges[band] = within.to(device=out_device)
            updated = torch.where(within, updated, torch.nan)
        if error is not None:
            band_error = error[..., j]
            errors.append(torch.where(ranges[band], band_error, torch.nan) if band in ranges else band_error)
        magnitudes.append(updated)

    standardised_mag = torch.stack(magnitudes, dim=-1)
    result["mag"] = move_tensor(standardised_mag, out_device, out_dtype)
    result["flux"] = move_tensor(
        torch.pow(10.0, 0.4 * (zero_points - standardised_mag)), out_device, out_dtype
    )
    result["flux_error"] = torch.stack(errors, dim=-1) if errors else None
    if ranges:
        result["within_range"] = ranges


def _scale_error_correction(
    name: str,
    result: dict,
    g_mag: Tensor,
    default_rel: str,
) -> None:
    if result.get("flux_error") is None:
        return
    s_rel, _, _, info, is_user = _resolve_system(name, default_rel)
    if is_user:
        return
    s_meta = _assets.systems_meta(s_rel)
    full_label = info.get("full_label", info["label"])
    correction_bands = s_meta.get("_correction_bands", {}).get(full_label)
    if correction_bands is None:
        return
    error = result["flux_error"]
    g_mag = move_tensor(g_mag, error.device, error.dtype)
    factors = correction_factors(full_label, g_mag, release=s_rel)
    bands = result["bands"]
    if bands != correction_bands:
        by_band = dict(zip(correction_bands, factors.unbind(-1), strict=True))
        unit = torch.ones_like(g_mag)
        factors = torch.stack([by_band.get(b, unit) for b in bands], dim=-1)
    result["flux_error"] = result["flux_error"] * factors


def _df_to_photometry_results(df, release: str | None = None) -> tuple[dict[str, dict], dict[str, str]]:
    """Extract ``generate()``-style result dict + ``{canonical: prefix}`` map from a DataFrame."""
    if release is None:
        release = df.attrs.get("data_release")
        if release is None and any(str(col).startswith("DR4_") for col in df.columns):
            release = "dr4"
    rel = _assets.parse_release(release)
    cols = set(df.columns)
    meta = _assets.systems_meta(rel)
    results: dict[str, dict] = {}
    label_prefixes: dict[str, str] = {}
    for canonical, info in meta.items():
        if canonical.startswith("_"):
            continue
        bands = list(info["bands"])
        full_label = info.get("full_label", info["label"])
        short_label = info["label"]
        prefix = next(
            (
                pfx
                for pfx in (full_label, canonical, short_label)
                if any(
                    f"{pfx}_{kind}_{b}" in cols
                    for kind in ("flux", "flux_error", "mag")
                    for b in bands
                )
            ),
            None,
        )
        if prefix is None:
            continue
        label_prefixes[canonical] = prefix
        present_bands = [
            b
            for b in bands
            if any(f"{prefix}_{kind}_{b}" in cols for kind in ("flux", "flux_error", "mag"))
        ]
        # Need full band set if all bands exist, else keep present subset
        use_bands = bands if all(f"{prefix}_mag_{b}" in cols or f"{prefix}_flux_error_{b}" in cols for b in bands) else present_bands
        n = len(df)
        entry: dict = {"bands": use_bands}
        for key, col_kind in (("mag", "mag"), ("flux", "flux"), ("flux_error", "flux_error")):
            if all(f"{prefix}_{col_kind}_{b}" in cols for b in use_bands):
                arr = np.stack([df[f"{prefix}_{col_kind}_{b}"].to_numpy(dtype=np.float64) for b in use_bands], axis=1)
                entry[key] = torch.as_tensor(arr, dtype=torch.float64)
            elif key == "flux" or key == "mag":
                entry[key] = torch.full((n, len(use_bands)), torch.nan, dtype=torch.float64)
        results[canonical] = entry
    if not results:
        raise ValueError("No recognised photometric system columns found in DataFrame")
    return results, label_prefixes


def _apply_photometry_results_to_df(df, results: dict[str, dict], label_prefixes: dict[str, str]):
    out_df = df.copy()
    for name, res in results.items():
        prefix = label_prefixes[name]
        for j, b in enumerate(res["bands"]):
            for key, col_kind in (("mag", "mag"), ("flux", "flux"), ("flux_error", "flux_error")):
                col_name = f"{prefix}_{col_kind}_{b}"
                if key in res and res[key] is not None and col_name in out_df.columns:
                    out_df[col_name] = res[key].detach().cpu().numpy()[:, j]
    return out_df


def apply_colour_equation(
    results: dict[str, dict],
    *,
    release: str | None = None,
):
    """Apply configured colour equations to a ``generate()`` output dict or ``DataFrame``."""
    is_df = hasattr(results, "columns") and hasattr(results, "copy")
    if is_df:
        df_in = results
        res_dict, prefixes = _df_to_photometry_results(df_in, release=release)
        updated = apply_colour_equation(res_dict, release=release)
        return _apply_photometry_results_to_df(df_in, updated, prefixes)
    out: dict[str, dict] = {}
    for name, res in results.items():
        r_copy = dict(res)
        rel, canonical, _, info, is_user = _resolve_system(name, release)
        if not is_user:
            _maybe_apply_colour_equation(r_copy, rel, canonical, info)
        out[name] = r_copy
    return out


def apply_error_correction(
    results: dict[str, dict],
    g_mag: Tensor | None = None,
    *,
    release: str | None = None,
):
    """Apply tabulated G-magnitude error correction factors to a ``generate()`` dict or ``DataFrame``."""
    is_df = hasattr(results, "columns") and hasattr(results, "copy")
    if is_df:
        df_in = results
        res_dict, prefixes = _df_to_photometry_results(df_in, release=release)
        updated = apply_error_correction(res_dict, g_mag=g_mag, release=release)
        return _apply_photometry_results_to_df(df_in, updated, prefixes)
    if release is None:
        rel = next(
            (s_rel for name in results for s_rel, _, _, _, is_user in [_resolve_system(name, None)] if not is_user),
            _assets.DEFAULT_RELEASE,
        )
    else:
        rel = _assets.parse_release(release)
    meta = _assets.systems_meta(rel)
    gaia_sys = meta.get("_gaia_vega_system")
    if g_mag is None:
        if gaia_sys is None:
            raise ValueError(f"No Gaia Vega reference system configured for release {rel!r}")
        for name, res in results.items():
            _, canonical, _, _, is_user = _resolve_system(name, rel)
            if not is_user and canonical == gaia_sys:
                g_mag = res["mag"][..., res["bands"].index("G")]
                break
        if g_mag is None:
            raise ValueError(
                f"g_mag is required when {gaia_sys!r} is not present in photometry results"
            )
    out: dict[str, dict] = {}
    for name, res in results.items():
        r_copy = dict(res)
        _scale_error_correction(name, r_copy, g_mag, rel)
        out[name] = r_copy
    return out


def generate(
    xp,
    systems_: _System | Iterable[_System],
    *,
    error_correction: bool = False,
    truncation: bool | None = None,
    input_correction: bool = True,
    c5ppv_version: str | None = None,
) -> dict[str, dict]:
    """Synthetic photometry for ``xp`` in each system.

    Returns ``{system: {"bands", "flux", "flux_error", "mag"}}`` with ``[B, nb]``
    tensors on ``xp``'s device. ``truncation`` overrides ``xp.truncation``.
    Systems can be names or GaiaXPy ``PhotometricSystem`` members. Both use
    string keys in the result.
    DR4 input correction is enabled by default. DR4 standardised systems can
    include ``within_range`` flags keyed by passband.
    """
    if truncation is not None:
        xp = xp.truncated(truncation)
    selections = (
        (systems_,)
        if isinstance(systems_, str) or callable(getattr(systems_, "get_system_name", None))
        else systems_
    )
    names = tuple(dict.fromkeys(map(_system_name, selections)))
    if not names:
        raise ValueError("at least one photometric system is required")

    original_xp = xp._with_input_correction(input_correction)
    xp, error_scale = _normalised_errors(original_xp)
    rel_default = getattr(xp, "release", _assets.DEFAULT_RELEASE)
    packed_cov = xp._packed_covariance()
    prepared = {(xp.device, xp.dtype): (xp, packed_cov, error_scale)}
    kw = {"device": xp.device, "dtype": xp.dtype}
    results: dict[str, dict] = {}
    canonical_to_key: dict[str, str] = {}
    polynomials = {}

    entries = [(name, *_resolve_system(name, rel_default)) for name in names]
    builtins = tuple(sorted({
        canonical for _, rel, canonical, _, info, is_user in entries
        if not is_user and _filter_dtype(
            xp.dtype, _filter_peak(rel, _assets.system_asset_key(canonical, info, c5ppv_version))
        ) == xp.dtype
    }))
    grouped = {}
    if builtins:
        design, variance_basis, sizes = _group_builtin_designs(
            builtins, rel_default, xp.device, xp.dtype, c5ppv_version
        )
        if packed_cov is not None:
            with torch.inference_mode(False):
                variance_design = design if variance_basis is None else variance_basis[0]
                variance_design.packed_basis_products()
        flux, error = _raw(
            xp, design, packed_cov, variance_basis=variance_basis, error_scale=error_scale
        )
        split_errors = (None,) * len(sizes) if error is None else error.split(sizes, dim=-1)
        raw = zip(flux.split(sizes, dim=-1), split_errors, strict=True)
        grouped = dict(zip(builtins, raw, strict=True))

    for name, rel, canonical, user_design, info, is_user in entries:
        if not is_user and canonical in grouped:
            key = _assets.system_asset_key(canonical, info, c5ppv_version)
            zp = _assets.tensor("systems", f"{key}/zero_points", release=rel, **kw)
            off = _assets.tensor("systems", f"{key}/offsets", release=rel, **kw)
            flux, error = grouped[canonical]
            if canonical in canonical_to_key:
                # Keep independently returned arrays for explicitly requested aliases.
                flux = flux.clone()
                if error is not None:
                    error = error.clone()
        elif is_user:
            if rel != rel_default:
                raise ValueError(f"{name} belongs to {rel}, but the spectra belong to {rel_default}")
            dtype = _filter_dtype(xp.dtype, info["design_peak"])
            dev = torch.device("cpu") if dtype != xp.dtype and xp.device.type == "mps" else xp.device
            design = user_design.to(device=dev, dtype=dtype)
            zp = torch.as_tensor(info["zero_points"], device=dev, dtype=dtype)
            off = torch.as_tensor(info["offsets"], device=dev, dtype=dtype)
        else:
            key = _assets.system_asset_key(canonical, info, c5ppv_version)
            design = XPDesign._photometric(
                canonical, xp.device, xp.dtype, release=rel, c5ppv_version=c5ppv_version
            )
            typed = {"device": design.device, "dtype": design.dtype, "release": rel}
            zp = _assets.tensor("systems", f"{key}/zero_points", **typed)
            off = _assets.tensor("systems", f"{key}/offsets", **typed)

        if is_user or canonical not in grouped:
            typed_key = (design.device, design.dtype)
            if typed_key not in prepared:
                local = original_xp.to(device=design.device, dtype=design.dtype)
                local, local_scale = _normalised_errors(local)
                prepared[typed_key] = (local, local._packed_covariance(), local_scale)
            local, local_cov, local_scale = prepared[typed_key]
            flux, error = _raw(local, design, local_cov, error_scale=local_scale)

        if info["standardised"]:
            if error is not None:
                safe_f = torch.where(flux != 0, flux, torch.ones_like(flux))
                error = torch.where(flux != 0, error * ((flux + off) / safe_f).abs(), torch.nan)
            flux = flux + off
        result = {
            "bands": list(info["bands"]),
            "flux": flux,
            "flux_error": error,
            "mag": _mag(flux, zp),
        }
        if not is_user:
            _maybe_apply_colour_equation(result, rel, canonical, info)
        if "polynomial_standardisation" in info:
            polynomials[name] = (info["polynomial_standardisation"], zp)
        results[name] = result
        canonical_to_key[canonical] = name

    if polynomials or (error_correction and xp.errors is not None):
        meta = _assets.systems_meta(rel_default)
        gaia_sys = meta.get("_gaia_vega_system")
        if gaia_sys is not None:
            version = "c5ppv200" if rel_default == "dr4" else None
            if gaia_sys in canonical_to_key and (version is None or c5ppv_version == version):
                g_res = results[canonical_to_key[gaia_sys]]
            else:
                g_des = XPDesign._photometric(
                    gaia_sys, xp.device, xp.dtype, release=rel_default, c5ppv_version=version
                )
                key = _assets.system_asset_key(gaia_sys, meta[gaia_sys], version)
                g_zp = _assets.tensor("systems", f"{key}/zero_points", release=rel_default, **kw)
                g_flux, _ = _raw(xp, g_des, None, with_error=False)
                g_res = {"bands": list(meta[gaia_sys]["bands"]), "mag": _mag(g_flux, g_zp)}
            g_bands = g_res["bands"]
            g_mag = g_res["mag"][..., g_bands.index("G")]
            if error_correction:
                for name, result in results.items():
                    _scale_error_correction(name, result, g_mag, rel_default)
            if polynomials:
                bp_rp = g_res["mag"][..., g_bands.index("BP")] - g_res["mag"][..., g_bands.index("RP")]
                for name, (spec, zp) in polynomials.items():
                    _apply_polynomial_standardisation(results[name], spec, zp, bp_rp, g_mag)
    return results
