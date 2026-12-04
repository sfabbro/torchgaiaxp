"""Packaged GaiaXPy configuration per data release, cached per device and dtype."""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
import torch

from ._tensor import from_host

BANDS = ("bp", "rp")
DEFAULT_RELEASE = "dr3"
BP_WL = (330.0, 643.0)
RP_WL = (635.0, 1020.0)
TELESCOPE_PUPIL_AREA = 0.7278  # m^2
#: hc in W s nm (GaiaXPy 2.2+: SI 2019 Planck constant 6.62607015e-34).
HC = 1.0e9 * 2.99792458e8 * 6.62607015e-34

_EXTRA_RELEASES: dict[str, Path] = {}
_TENSORS: dict[tuple, torch.Tensor] = {}
_CACHE_CLEARERS: list = []


def register_cache_clearer(fn) -> None:
    """Register a zero-arg callback to clear derived asset caches on release changes."""
    _CACHE_CLEARERS.append(fn)


def _normalize_release(release: str) -> str:
    return str(release).strip().lower().removeprefix("gaia ")


def register_release(release: str, asset_dir: str | Path) -> None:
    """Register an external directory of release assets (e.g. a DR4 pre-release)."""
    rel = _normalize_release(release)
    if not rel:
        raise ValueError(f"invalid Gaia release {release!r}")
    path = Path(asset_dir)
    if not (path / "instrument.json").is_file():
        raise FileNotFoundError(f"Expected instrument.json in {path}")
    _EXTRA_RELEASES[rel] = path
    _npz.cache_clear()
    _json.cache_clear()
    _TENSORS.clear()
    for clear in _CACHE_CLEARERS:
        clear()


@cache
def _packaged_releases() -> frozenset[str]:
    root = resources.files("torchgaiaxp") / "_assets"
    return frozenset(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / "instrument.json").is_file()
    )


def available_releases() -> tuple[str, ...]:
    """Return all packaged (and registered) Gaia data release labels."""
    return tuple(sorted(_packaged_releases().union(_EXTRA_RELEASES)))


def parse_release(release: str | None) -> str:
    """Normalize and validate a Gaia data release label (default ``'dr3'``)."""
    rel = DEFAULT_RELEASE if release is None else _normalize_release(release)
    if rel not in _EXTRA_RELEASES and rel not in _packaged_releases():
        raise ValueError(f"unknown Gaia release {release!r}; available: {list(available_releases())}")
    return rel


def _asset_path(release: str, filename: str):
    rel = parse_release(release)
    if rel in _EXTRA_RELEASES:
        return _EXTRA_RELEASES[rel] / filename
    return resources.files("torchgaiaxp") / "_assets" / rel / filename


@cache
def _npz(release: str, name: str) -> dict[str, np.ndarray]:
    asset = _asset_path(release, name)
    with resources.as_file(asset) as path, np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@cache
def _json(release: str, name: str) -> dict:
    asset = _asset_path(release, name)
    with resources.as_file(asset) as path:
        return json.loads(Path(path).read_text(encoding="utf-8"))


def instrument_meta(release: str = DEFAULT_RELEASE) -> dict:
    return _json(parse_release(release), "instrument.json")


def systems_meta(release: str = DEFAULT_RELEASE) -> dict:
    return _json(parse_release(release), "systems.json")


def band_wl_range(band: str, release: str = DEFAULT_RELEASE) -> tuple[float, float]:
    b = band.lower()
    if b not in BANDS:
        raise ValueError(f"invalid band {band!r}; expected 'bp' or 'rp'")
    meta = instrument_meta(release)
    lo, hi = meta[f"{b}_wl"]
    return float(lo), float(hi)


def n_bases_for_release(band: str | None = None, release: str = DEFAULT_RELEASE):
    meta = instrument_meta(release)
    nb = meta["n_bases"]
    if band is None:
        return int(nb["bp"]), int(nb["rp"])
    b = band.lower()
    if b not in BANDS:
        raise ValueError(f"invalid band {band!r}; expected 'bp' or 'rp'")
    return int(nb[b])


def _positive_integers(values) -> set[int]:
    if isinstance(values, torch.Tensor):
        valid = torch.isfinite(values) & (values > 0)
        unique = values.detach()[valid].unique().tolist()
    else:
        valid = np.isfinite(values) & (values > 0)
        unique = np.unique(values[valid])
    return {int(value) for value in unique}


def resolve_release(
    solution_id=None,
    n_parameters=None,
    release: str | None = None,
    *,
    allow_unresolved: bool = False,
) -> str:
    """Resolve and validate Gaia release from explicit arg, solution_id, or n_parameters."""
    explicit = None if release is None else parse_release(release)
    instruments = {rel: instrument_meta(rel) for rel in available_releases()}
    detected = None
    vals: set[str] = set()

    if solution_id is not None:
        arr = solution_id if isinstance(solution_id, torch.Tensor) else np.asarray(solution_id)
        vals = {str(value) for value in _positive_integers(arr)}
        matched = {
            rel for rel, meta in instruments.items() if vals.intersection(meta.get("solution_ids", ()))
        }
        if len(matched) > 1:
            raise ValueError(f"input mixes solution_ids from multiple releases: {sorted(matched)}")
        if matched:
            detected = next(iter(matched))
            if explicit is not None and detected != explicit:
                raise ValueError(
                    f"input solution_id corresponds to {detected!r}, conflicts with release={explicit!r}"
                )

    if n_parameters is not None:
        arr = n_parameters if isinstance(n_parameters, torch.Tensor) else np.asarray(n_parameters)
        if arr.ndim == 1 and arr.shape[0] == 2:
            arr = arr[None, :]
        if arr.ndim >= 2 and arr.shape[-1] == 2:
            bp_vals = _positive_integers(arr[..., 0])
            rp_vals = _positive_integers(arr[..., 1])
            if bp_vals or rp_vals:
                matched = set()
                for rel, meta in instruments.items():
                    nb = meta["n_bases"]
                    if (not bp_vals or bp_vals == {int(nb["bp"])}) and (
                        not rp_vals or rp_vals == {int(nb["rp"])}
                    ):
                        matched.add(rel)
                supported_bp = {int(meta["n_bases"]["bp"]) for meta in instruments.values()}
                supported_rp = {int(meta["n_bases"]["rp"]) for meta in instruments.values()}
                known_width = bool(bp_vals & supported_bp or rp_vals & supported_rp)
                if not matched and (explicit or detected or known_width or len(bp_vals) > 1 or len(rp_vals) > 1):
                    raise ValueError(
                        "input has incompatible Gaia release n_parameters "
                        f"(BP={sorted(bp_vals)}, RP={sorted(rp_vals)})"
                    )
                release_hint = explicit or detected
                if matched and release_hint is not None and release_hint not in matched:
                    raise ValueError(
                        f"input n_parameters corresponds to {sorted(matched)}, "
                        f"conflicts with release={release_hint!r}"
                    )
                if len(matched) == 1:
                    detected = next(iter(matched))

    if vals and explicit is None and detected is None and not allow_unresolved:
        raise ValueError("Cannot infer the Gaia release from solution_id. Supply release explicitly.")
    return explicit or detected or DEFAULT_RELEASE


def resolve_system_name(name: str, release: str | None = None) -> tuple[str, str]:
    """Resolve canonical or legacy-alias system name -> ``(release, canonical_name)``."""
    search_releases = (parse_release(release),) if release is not None else available_releases()
    for rel in search_releases:
        meta = systems_meta(rel)
        if name in meta and not name.startswith("_"):
            return rel, name
        aliases = meta.get("_aliases", {})
        if name in aliases:
            return rel, aliases[name]
    known = sorted(
        k
        for rel in search_releases
        for k in systems_meta(rel)
        if not k.startswith("_")
    )
    raise KeyError(f"unknown photometric system {name!r}; known: {known}")


def instrument_array(key: str, release: str = DEFAULT_RELEASE) -> np.ndarray:
    return _npz(parse_release(release), "instrument.npz")[key]


def system_array(key: str, release: str = DEFAULT_RELEASE) -> np.ndarray:
    return _npz(parse_release(release), "systems.npz")[key]


def system_asset_key(canonical: str, info: dict, c5ppv_version: str | None = None) -> str:
    if c5ppv_version not in (None, "c5ppv200", "c5ppv221"):
        raise ValueError("c5ppv_version must be 'c5ppv200' or 'c5ppv221'")
    if c5ppv_version == "c5ppv200" and info.get("c5ppv200"):
        return f"{canonical}/c5ppv200"
    return canonical


def tensor(
    store: str,
    key: str,
    device=None,
    dtype=torch.float64,
    release: str = DEFAULT_RELEASE,
) -> torch.Tensor:
    """Cache an owned, contiguous tensor for a given asset, device and dtype."""
    rel = parse_release(release)
    device = torch.device(device) if device is not None else torch.device("cpu")
    cache_key = (rel, store, key, str(device), dtype)
    hit = _TENSORS.get(cache_key)
    if hit is None:
        array = _npz(rel, f"{store}.npz")[key]
        # The constants are shared across inference and differentiable workflows.
        with torch.inference_mode(False):
            hit = from_host(array, device=device, dtype=dtype).contiguous()
        _TENSORS[cache_key] = hit
    return hit
