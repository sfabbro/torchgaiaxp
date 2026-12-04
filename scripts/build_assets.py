"""Extract GaiaXPy configuration tables per release into torchgaiaxp npz/json assets.

Run with GaiaXPy 3.0 or newer installed (build time only).
GaiaXPy's configuration is BSD-3 (DPAC CU5/DPCI); see LICENSE-GAIAXPY.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from ast import literal_eval
from pathlib import Path

import gaiaxpy
import numpy as np
import pandas as pd
import yaml
from gaiaxpy import PhotometricSystem
from gaiaxpy.calibrator.external_instrument_model import ExternalInstrumentModel
from gaiaxpy.config.paths import config_path
from gaiaxpy.converter.config import get_bands_config
from gaiaxpy.core import satellite
from gaiaxpy.core.config import load_xpmerge_from_file, load_xpsampling_from_file
from gaiaxpy.core.config_dispatcher import (
    CalibratorDispatcher,
    ConverterDispatcher,
    ErrorCorrectorDispatcher,
)
from gaiaxpy.core.generic_functions import parse_config
from gaiaxpy.core.generic_variables import (
    DEFAULT_MODELS,
    INV_BASIS_TYPES,
    RELEASES,
    n_params_dict,
    release_solution_id,
)
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.input_reader.input_correction import prepare_corrections
from gaiaxpy.photometric_system.photometric_system import create_system
from scipy import interpolate

OUT = Path(__file__).resolve().parents[1] / "src" / "torchgaiaxp" / "_assets"
CONFIG = Path(config_path)

LEGACY_DR3_ALIASES = {
    "Gaia_DR3_Vega": "DR3_Gaia_Vega",
}
VERSIONED_DR4_LABELS = {"GaiaAb", "GaiaGaia", "GaiaVega"}


def _stack_designs(sampling: dict) -> np.ndarray:
    matrices = [np.asarray(sampling[b], np.float64).T for b in ("bp", "rp")]
    width = max(m.shape[-1] for m in matrices)
    padded = [np.pad(m, ((0, 0), (0, width - m.shape[-1]))) for m in matrices]
    return np.ascontiguousarray(np.stack(padded))


def _wl_ranges_for_release(release: str) -> tuple[list[float], list[float]]:
    bp_attr = getattr(satellite, f"BP_WL_{release.upper()}", satellite.BP_WL_DR3)
    rp_attr = getattr(satellite, f"RP_WL_{release.upper()}", satellite.RP_WL_DR3)
    return [float(bp_attr.low), float(bp_attr.high)], [float(rp_attr.low), float(rp_attr.high)]


def instrument_for_release(release: str) -> tuple[dict[str, np.ndarray], dict]:
    arrays: dict[str, np.ndarray] = {}
    is_dr4 = release == "dr4"
    basis_types = list(INV_BASIS_TYPES) if is_dr4 else ["basic"]
    models = DEFAULT_MODELS[release]
    n_bases_map = n_params_dict[release]
    internal = get_bands_config(parse_config(ConverterDispatcher().build(release=release)))
    bands = (("bp", internal.bpConfig), ("rp", internal.rpConfig))

    for band, cfg in bands:
        arrays[f"{band}_basis_function_id"] = np.array(int(cfg.uniqueId))
        if is_dr4:
            knots = np.asarray(cfg.knots, np.float64)
            degree = int(cfg.order) - 1
            n = len(knots) - degree - 1
            tr = np.asarray(cfg.transformationMatrix, np.float64).reshape(
                int(cfg.transformedSetDimension), n
            )
            arrays[f"{band}_internal_knots"] = knots
            arrays[f"{band}_internal_degree"] = np.array(degree)
        else:
            tr = np.asarray(cfg.transformationMatrix, np.float64).reshape(
                int(cfg.dimension), int(cfg.transformedSetDimension)
            )
            arrays[f"{band}_internal_range"] = np.array(cfg.range, np.float64)
            arrays[f"{band}_internal_norm_range"] = np.array(cfg.normalizedRange, np.float64)
        arrays[f"{band}_internal_transform"] = tr
        arrays[f"{band}_internal_transform_T"] = np.ascontiguousarray(tr.T)

    for basis_type in basis_types:
        samp_files = CalibratorDispatcher().build(
            sampling=np.array([400.0, 500.0]), release=release, basis_type=basis_type
        )
        for band in ("bp", "rp"):
            model_ = ExternalInstrumentModel.from_config_npz(
                samp_files[band]["dispersion"],
                samp_files[band]["response"],
                samp_files[band]["bases"],
            )
            for name, table, x, y in (
                ("dispersion", model_.dispersion, "wavelength", "pseudo-wavelength"),
                ("response", model_.response, "wavelength", "response"),
            ):
                if is_dr4:
                    spline = interpolate.make_interp_spline(table[x], table[y], bc_type="natural")
                    t, c, k = spline.tck
                else:
                    t, c, k = interpolate.splrep(table[x], table[y], s=0)
                arrays[f"{basis_type}/{band}_{name}_knots"] = np.asarray(t, np.float64)
                arrays[f"{basis_type}/{band}_{name}_coeffs"] = np.asarray(c, np.float64)
                arrays[f"{basis_type}/{band}_{name}_degree"] = np.array(k)
                if not is_dr4:
                    arrays[f"{basis_type}/{band}_{name}_x"] = np.asarray(table[x], np.float64)
                    arrays[f"{basis_type}/{band}_{name}_y"] = np.asarray(table[y], np.float64)
            bases = model_.bases
            inv = np.asarray(bases["inverseBasesCoefficients"], np.float64)
            if is_dr4:
                inverse_matrix = inv @ arrays[f"{band}_internal_transform"]
            else:
                tr = np.asarray(bases["transformationMatrix"], np.float64)
                arrays[f"{basis_type}/{band}_inverse_coefficients"] = inv
                arrays[f"{basis_type}/{band}_inverse_transform"] = tr
                arrays[f"{basis_type}/{band}_pwl_range"] = np.array(
                    [bases["pwlRangeMin"], bases["pwlRangeMax"]], np.float64
                )
                arrays[f"{basis_type}/{band}_norm_range"] = np.array(
                    [bases["normRangeMin"], bases["normRangeMax"]], np.float64
                )
                inverse_matrix = tr @ inv
            # Pre-combined contiguous [n_inv, n_bases] for single-matmul & MPS safety.
            arrays[f"{basis_type}/{band}_inverse_matrix"] = np.ascontiguousarray(inverse_matrix.T)

    if is_dr4:
        for band, correction in prepare_corrections().items():
            arrays[f"input_correction/{band}/min"] = correction["mag_min"]
            arrays[f"input_correction/{band}/max"] = correction["mag_max"]
            arrays[f"input_correction/{band}/offsets"] = correction["corr"]

    with open(CONFIG / "config.yaml", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)
    disp_cfg = cfg_yaml["core"][release]
    disp_path = CONFIG / disp_cfg["path"] / disp_cfg["dispersion_function"]
    table = pd.read_csv(disp_path, comment="#", **CSV_FLOAT_PRECISION_KWARGS)
    arrays["dispersion_function_wl"] = table["wl_nm"].to_numpy(np.float64)
    arrays["dispersion_function_bp_pwl"] = table["bp_pwl"].to_numpy(np.float64)
    arrays["dispersion_function_rp_pwl"] = table["rp_pwl"].to_numpy(np.float64)

    nosamp_file = CalibratorDispatcher().build(sampling=None, release=release, basis_type="basic")
    grid, merge = load_xpmerge_from_file(nosamp_file)
    sampling = load_xpsampling_from_file(nosamp_file)
    arrays["default_grid"] = np.asarray(grid, np.float64)
    # Store design already in [2, G, N] contiguous layout.
    arrays["default_design"] = _stack_designs(sampling)
    arrays["default_merge"] = np.stack([np.asarray(merge[b], np.float64) for b in ("bp", "rp")])

    bp_wl, rp_wl = _wl_ranges_for_release(release)
    meta = {
        "release": release,
        "bp_wl": bp_wl,
        "rp_wl": rp_wl,
        "n_bases": {b: int(n_bases_map[b]) for b in ("bp", "rp")},
        "models": dict(models),
        "basis_types": basis_types,
        "solution_ids": list(release_solution_id.get(release, [])),
        "gaiaxpy_version": gaiaxpy.__version__,
    }
    if is_dr4:
        meta.update(basis_family="bspline", input_correction=True)
    return arrays, meta


def systems_for_release(release: str) -> tuple[dict[str, np.ndarray], dict]:
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}
    aliases: dict[str, str] = {}
    prefix = f"{release.upper()}_"

    def store_system(key, system, bands, zero_points, offsets):
        sys_file = system.get_system_file()
        _, merge = load_xpmerge_from_file(sys_file)
        arrays[f"{key}/design"] = _stack_designs(load_xpsampling_from_file(sys_file))
        arrays[f"{key}/merge"] = np.stack([np.asarray(merge[b], np.float64) for b in ("bp", "rp")])
        arrays[f"{key}/zero_points"] = np.asarray(zero_points, np.float64)
        arrays[f"{key}/offsets"] = (
            np.zeros(len(bands), np.float64) if offsets is None else np.asarray(offsets, np.float64)
        )

    for member in PhotometricSystem:
        system = member.value
        if getattr(system, "release", release) != release:
            continue
        bands = list(member.get_bands())
        store_system(member.name, system, bands, member.get_zero_points(), member.get_offsets())
        full_label = member.get_system_full_label()
        info = meta[member.name] = {
            "label": member.get_system_label(),
            "full_label": full_label,
            "bands": bands,
            "standardised": type(system).__name__.startswith("Standardised"),
            "release": release,
        }
        polynomial = member.get_polynomial_standardisation()
        if polynomial is not None:
            info["polynomial_standardisation"] = polynomial["bands"]
        if release == "dr4" and info["label"] in VERSIONED_DR4_LABELS:
            variant = create_system(
                system.name, is_builtin=True, release=release, c5ppv_version="c5ppv200"
            )
            if list(variant.get_bands()) != bands:
                raise ValueError(f"Gaia filter variant changes sample bands for {member.name}")
            store_system(
                f"{member.name}/c5ppv200", variant, bands,
                variant.get_zero_points(), variant.get_offsets(),
            )
            info["c5ppv200"] = True
        if member.name.startswith(prefix):
            aliases[member.name[len(prefix) :]] = member.name

    if release == "dr3":
        aliases.update(LEGACY_DR3_ALIASES)

    with open(CONFIG / "config.yaml", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)

    correction = {}
    err_disp = ErrorCorrectorDispatcher()
    corr_dir, pattern = err_disp.resolve(release)
    for path in sorted(Path(corr_dir).glob(pattern.replace("{system}", "*"))):
        label = path.name.split("-")[2]
        frame = pd.read_csv(path, comment="#", **CSV_FLOAT_PRECISION_KWARGS)
        factor_columns = [c for c in frame.columns if c.startswith("factor_")]
        arrays[f"correction/{label}/min"] = frame["min_Gmag_bin"].to_numpy(np.float64)
        arrays[f"correction/{label}/max"] = frame["max_Gmag_bin"].to_numpy(np.float64)
        arrays[f"correction/{label}/factors"] = frame[factor_columns].to_numpy(np.float64)
        correction[label] = [c.removeprefix("factor_") for c in factor_columns]

    colour = {}
    ce_cfg = cfg_yaml.get("colour_equation", {}).get(release)
    if ce_cfg is not None:
        ce_dir = CONFIG / ce_cfg["path"]
        for path in sorted(ce_dir.glob("*_colour_eq.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            label = next(k for k in data if k != "gaiaxpy_metadata")
            section = data[label]
            poly = section["POLY_COEFFICIENTS"]
            if isinstance(poly, str):
                poly = literal_eval(poly)
            crange = section["COLOUR_RANGE"]
            if isinstance(crange, str):
                crange = literal_eval(crange)
            colour[label] = {
                "filter": section["FILTER"],
                "colour_index": section["COLOUR_INDEX"],
                "colour_range": [float(v) for v in crange],
                # numpy.poly1d order (highest power first), as GaiaXPy uses it.
                "poly": [float(v) for v in list(poly)[::-1]],
            }

    gaia_vega_name = f"{release.upper()}_Gaia_Vega"
    meta["_aliases"] = aliases
    meta["_correction_bands"] = correction
    meta["_colour_equations"] = colour
    meta["_gaia_vega_system"] = gaia_vega_name if gaia_vega_name in meta else None
    meta["_gaiaxpy_version"] = gaiaxpy.__version__
    return arrays, meta


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="append", choices=RELEASES)
    for rel in parser.parse_args().release or RELEASES:
        rel_dir = OUT / rel
        rel_dir.mkdir(parents=True, exist_ok=True)
        inst_arrays, inst_meta = instrument_for_release(rel)
        np.savez_compressed(rel_dir / "instrument.npz", **inst_arrays)
        (rel_dir / "instrument.json").write_text(json.dumps(inst_meta, indent=1, sort_keys=True))
        sys_arrays, sys_meta = systems_for_release(rel)
        np.savez_compressed(rel_dir / "systems.npz", **sys_arrays)
        (rel_dir / "systems.json").write_text(json.dumps(sys_meta, indent=1, sort_keys=True))
        print(f"assets written for {rel} to {rel_dir}")
