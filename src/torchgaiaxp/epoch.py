"""Gaia DR4 epoch/transit-level XP spectra (``xp_epoch_spectrum`` & ``xp_epoch_crowding``)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import Tensor

from ._epoch_fit import (
    BSplineBasis,
    ConcatenatedBasis,
    EpochScaledBasesModel,
    LinearSourceModel,
    ScaledBasis,
    SourceEpochData,
    SourceUpdate,
    TopHatBasis,
)
from ._epoch_io import (
    EpochSpectra,
    _epoch_array,
    _read_epoch_rows,
    _records_for_row,
    load_epoch_spectra,
    load_epoch_spectra_from_avro,
)
from ._epoch_model import (
    Calibration,
    CalibrationLibrary,
    CcdGate,
    CcdRow,
    EpochSpectrum,
    Fov,
    InstrumentModel,
    LazyCalibrationLibrary,
    LsqSolution,
    XpType,
    XpWindowClass,
    _epoch_response,
    _transit_ccd_row,
    _transit_fov_index,
    _transit_obmt_ns,
    load_calibration_libraries,
    write_calibration_libraries_hdf5,
)
from ._tensor import as_tensor, check_mps_device, from_host, move_tensor, resolve_dtype
from .archive import DEFAULT_ARCHIVE_SERVER
from .basis import internal_design
from .continuous import Sampled, _interp
from .io import _arrow_list_to_numpy, _df_array_col

__all__ = [
    "BSplineBasis",
    "Calibration",
    "CalibrationLibrary",
    "CcdGate",
    "CcdRow",
    "ConcatenatedBasis",
    "EpochScaledBasesModel",
    "EpochSpectra",
    "EpochSpectrum",
    "Fov",
    "InstrumentModel",
    "LazyCalibrationLibrary",
    "LinearSourceModel",
    "LsqSolution",
    "ScaledBasis",
    "SourceEpochData",
    "SourceUpdate",
    "TopHatBasis",
    "XPEpochSpectra",
    "XpType",
    "XpWindowClass",
    "decode_transit_id",
    "evaluate_aij",
    "evaluate_design",
    "load_calibration_libraries",
    "load_epoch_spectra",
    "load_epoch_spectra_from_avro",
    "write_calibration_libraries_hdf5",
]

#: Bits in DR4 ``bp/rp_ccd_proc_flags`` indicating invalid/excluded transit spectra:
#: bit 0 (no data), 1 (unrecoverable truncation), 4 (no calibration), 7 (pre-filtered), 8 (rejected).
DEFAULT_EXCLUDE_PROC_BITS = (1 << 0) | (1 << 1) | (1 << 4) | (1 << 7) | (1 << 8)
CROWDING_ENTRY_BIT = 1 << 13
_EPOCH_DESIGN_CHUNK = 16_384


def decode_transit_id(transit_id: Tensor) -> dict[str, Tensor]:
    """Decode Gaia transit IDs.

    ``obmt_ns`` is in nanoseconds and ``fov`` uses Archive numbering (1/2).
    The calibration library uses the same times with zero-based FoV selectors.
    """
    transit_id = torch.as_tensor(transit_id)
    if transit_id.is_floating_point() or transit_id.is_complex() or transit_id.dtype == torch.bool:
        raise TypeError("transit_id must be an integer tensor")
    transit_id = transit_id.to(torch.int64)
    return {
        "obmt_ns": _transit_obmt_ns(transit_id),
        "fov": 1 + _transit_fov_index(transit_id),
        "ccd_row": _transit_ccd_row(transit_id),
        "af1_ac_pixel": transit_id & 0x0FFF,
    }


def _masked_indices_to_mask(indices_col, shape: tuple[int, ...]) -> np.ndarray:
    """Convert variable-length ``bp/rp_masked_samples`` index lists to boolean ``True=valid`` mask."""
    mask = np.ones(shape, dtype=bool)
    for i, idxs in enumerate(indices_col):
        arr = _epoch_array(idxs, dtype=np.int64)
        if arr is None:
            continue
        valid_idx = arr[(arr >= 0) & (arr < shape[-1])]
        if valid_idx.size:
            mask[i, valid_idx] = False
    return mask


def _df_scalar_col(series: pd.Series, np_dt, missing) -> np.ndarray:
    if np_dt is np.int64:
        if pd.api.types.is_integer_dtype(series.dtype):
            return series.fillna(missing).to_numpy(dtype=np.int64)
        if pd.api.types.is_float_dtype(series.dtype):
            arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
            return np.where(np.isfinite(arr), arr, missing).astype(np.int64)
        vals = series.to_numpy(dtype=object)
        return np.asarray([missing if pd.isna(v) else int(v) for v in vals], dtype=np.int64)
    if np_dt is bool:
        if pd.api.types.is_bool_dtype(series.dtype):
            return series.fillna(bool(missing)).to_numpy(dtype=bool)
        vals = series.to_numpy(dtype=object)
        return np.asarray([bool(missing) if pd.isna(v) else bool(v) for v in vals], dtype=bool)
    if series.dtype == object:
        vals = series.to_numpy(dtype=object)
        return np.where(pd.isna(vals), missing, vals).astype(np_dt)
    return series.to_numpy(dtype=np_dt, na_value=missing)


def _arrow_scalar_col(column: pa.ChunkedArray, np_dt, missing) -> np.ndarray:
    if pa.types.is_null(column.type):
        return np.full(len(column), missing, dtype=np_dt)
    if column.null_count == 0:
        return column.to_numpy(zero_copy_only=False).astype(np_dt, copy=False)
    if np_dt is np.int64:
        if pa.types.is_integer(column.type):
            return (
                pc.fill_null(column, int(missing))
                .to_numpy(zero_copy_only=False)
                .astype(np.int64, copy=False)
            )
        if pa.types.is_floating(column.type):
            arr = column.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            return np.where(np.isfinite(arr), arr, missing).astype(np.int64)
        return np.asarray(
            [missing if v is None else int(v) for v in column.to_pylist()], dtype=np.int64
        )
    if np_dt is bool:
        if pa.types.is_boolean(column.type):
            return (
                pc.fill_null(column, bool(missing))
                .to_numpy(zero_copy_only=False)
                .astype(bool, copy=False)
            )
        return np.asarray(
            [bool(missing) if v is None else bool(v) for v in column.to_pylist()], dtype=bool
        )
    if pa.types.is_floating(column.type) or pa.types.is_integer(column.type):
        return (
            pc.fill_null(pc.cast(column, pa.float64()), float(missing))
            .to_numpy(zero_copy_only=False)
            .astype(np_dt, copy=False)
        )
    return np.asarray([missing if v is None else float(v) for v in column.to_pylist()], dtype=np_dt)


@dataclass
class XPEpochSpectra:
    """``T`` transit-level BP/RP spectra (DR4 ``xp_epoch_spectrum``).

    ``flux`` has shape ``[T, 2, G]`` (per-band BP/RP) or ``[T, G]`` (single/merged).
    ``grid`` has shape ``[G]``, ``[T, G]``, ``[2, G]`` (shared per-band), or
    ``[T, 2, G]`` (per-transit DR4 ``bp/rp_pseudo_wavelength``). Supports vectorized
    sample/flag masking, pseudo-wavelength resampling, grouping by ``source_id``,
    and inverse-variance coaddition on CPU, CUDA, or MPS.
    """

    flux: Tensor  # [T, 2, G] or [T, G]
    grid: Tensor  # [G], [T, G], [2, G], or [T, 2, G]
    errors: Tensor | None = None
    source_id: Tensor | None = None  # [T] int64
    transit_id: Tensor | None = None  # [T] int64
    time: Tensor | None = None  # [T] or [T, 2]
    sample_mask: Tensor | None = None  # [T, 2, G] or [T, G] bool (True = valid)
    ccd_proc_flags: Tensor | None = None  # [T, 2] or [T] int
    ccd_info_flags: Tensor | None = None  # [T, 2] or [T] int
    crowding_flag: Tensor | None = None  # [T, 2] or [T] bool (True = crowded)
    quality_mask: Tensor | None = None  # [T, 2] or [T] bool (True = valid)
    release: str = "dr4"
    _grid_per_band: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.flux.ndim not in (2, 3) or (self.flux.ndim == 3 and self.flux.shape[1] != 2):
            raise ValueError("flux must have shape [T, G] or [T, 2, G]")
        check_mps_device(self.flux.device)
        n, width = len(self), self.flux.shape[-1]
        grid_shapes = {(width,), (n, width)}
        row_shapes = {(n,)}
        if self.flux.ndim == 3:
            grid_shapes.update({(2, width), (n, 2, width)})
            row_shapes.add((n, 2))
        if tuple(self.grid.shape) not in grid_shapes:
            raise ValueError(
                "grid shape must match the flux sample axis and any transit or band axes"
            )
        for name in ("errors", "sample_mask"):
            value = getattr(self, name)
            if value is not None and value.shape != self.flux.shape:
                raise ValueError(f"{name} must have the same shape as flux")
        for name in ("source_id", "transit_id"):
            value = getattr(self, name)
            if value is not None and value.shape != (n,):
                raise ValueError(f"{name} must have shape [T], with one value per transit")
        for name in ("time", "ccd_proc_flags", "ccd_info_flags", "crowding_flag", "quality_mask"):
            value = getattr(self, name)
            if value is not None and tuple(value.shape) not in row_shapes:
                raise ValueError(f"{name} shape must match the transit and optional band axes")
        if (
            self.flux.ndim == 3
            and self.grid.ndim == 2
            and self.grid.shape[0] == self.flux.shape[1]
            and self.grid.shape[0] != len(self)
        ):
            self._grid_per_band = True

    def _is_per_band_grid(self) -> bool:
        return (
            self.flux.ndim == 3
            and self.grid.ndim == 2
            and self.grid.shape[0] == self.flux.shape[1]
            and (self._grid_per_band or self.grid.shape[0] != len(self))
        )

    @property
    def device(self) -> torch.device:
        return self.flux.device

    @property
    def dtype(self) -> torch.dtype:
        return self.flux.dtype

    def __len__(self) -> int:
        return int(self.flux.shape[0])

    def __getitem__(self, index) -> XPEpochSpectra:
        band = None
        if isinstance(index, tuple):
            if self.flux.ndim != 3 or len(index) != 2:
                raise IndexError("Use [transit, band] to select bands from a BP/RP epoch batch")
            index, band = index
            if isinstance(band, (bool, np.bool_)) or (
                isinstance(band, Tensor) and band.ndim == 0 and band.dtype == torch.bool
            ):
                raise TypeError("Boolean scalar cannot be used to index XPEpochSpectra band")
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Boolean scalar cannot be used to index XPEpochSpectra")
        if isinstance(index, Tensor) and index.ndim == 0:
            if index.dtype == torch.bool:
                raise TypeError("0-D boolean tensor cannot be used to index XPEpochSpectra")
            if not index.is_floating_point() and not index.is_complex():
                index = int(index.item())
        if isinstance(index, (int, np.integer)):
            n = len(self)
            i = int(index)
            if i < 0:
                i += n
            if not 0 <= i < n:
                raise IndexError(f"index {index} out of range for {n} transits")
            index = slice(i, i + 1)
        per_band_grid = self._is_per_band_grid()
        values = {}
        for f in fields(self):
            if not f.init:
                continue
            value = getattr(self, f.name)
            if not isinstance(value, Tensor):
                values[f.name] = value
                continue
            if f.name == "grid":
                per_transit = not per_band_grid and value.ndim >= 2 and value.shape[0] == len(self)
                banded = value.ndim == 3 or per_band_grid
                value = value[index] if per_transit else value
                if band is not None and banded:
                    value = value[..., band, :]
            else:
                value = value[index]
                band_ndim = 3 if f.name in ("flux", "errors", "sample_mask") else 2
                if band is not None and value.ndim == band_ndim:
                    value = value[:, band]
            values[f.name] = value
        out = XPEpochSpectra(**values)
        if per_band_grid and out.flux.ndim == 3 and out.grid.ndim == 2:
            out._grid_per_band = True
        return out

    def to(self, device=None, dtype=None) -> XPEpochSpectra:
        target = self.device if device is None else torch.device(device)
        check_mps_device(target)
        values = {}
        for f in fields(self):
            if not f.init:
                continue
            v = getattr(self, f.name)
            if isinstance(v, Tensor):
                v = move_tensor(v, target, dtype if v.is_floating_point() else None)
            values[f.name] = v
        out = XPEpochSpectra(**values)
        out._grid_per_band = self._grid_per_band
        return out

    def has_crowding_entry(self) -> Tensor | None:
        """DR4 ``xp_epoch_crowding`` presence per transit/band (bit 13 of ``ccd_proc_flags``)."""
        if self.ccd_proc_flags is None:
            return None
        return (self.ccd_proc_flags & CROWDING_ENTRY_BIT) != 0

    def _sample_grid(self) -> Tensor:
        grid = self.grid
        if (
            self.flux.ndim == 3
            and grid.ndim == 2
            and not self._is_per_band_grid()
            and grid.shape[0] == len(self)
        ):
            grid = grid.unsqueeze(-2)
        return grid.expand_as(self.flux)

    def valid_mask(self, *, exclude_proc_bits: int = DEFAULT_EXCLUDE_PROC_BITS) -> Tensor:
        """Boolean validity mask matching ``self.flux.shape``."""
        valid = torch.isfinite(self.flux) & torch.isfinite(self._sample_grid())
        if self.errors is not None:
            valid = valid & torch.isfinite(self.errors) & (self.errors > 0)
        if self.sample_mask is not None:
            valid = valid & self.sample_mask
        if self.ccd_proc_flags is not None and exclude_proc_bits:
            pf = (self.ccd_proc_flags & exclude_proc_bits) == 0
            while pf.dim() < valid.dim():
                pf = pf.unsqueeze(-1)
            valid = valid & pf
        if self.crowding_flag is not None:
            cf = self.crowding_flag
            while cf.dim() < valid.dim():
                cf = cf.unsqueeze(-1)
            valid = valid & ~cf
        if self.quality_mask is not None:
            qm = self.quality_mask
            while qm.dim() < valid.dim():
                qm = qm.unsqueeze(-1)
            valid = valid & qm
        return valid

    def resample(self, target_grid: Tensor) -> XPEpochSpectra:
        """Interpolate per-transit ``grid`` onto a shared ``target_grid [G']``."""
        tgt = as_tensor(target_grid, device=self.device, dtype=self.dtype)
        if tgt.ndim != 1:
            raise ValueError("target_grid must be one-dimensional")
        xp = self._sample_grid()
        finite_grid = torch.isfinite(xp)
        valid = self.valid_mask()
        err_out = None
        width = self.flux.shape[-1]
        if width == 0:
            flux_out = self.flux.new_full((*self.flux.shape[:-1], tgt.numel()), torch.nan)
            if self.errors is not None:
                err_out = torch.full_like(flux_out, torch.nan)
        elif width == 1:
            exact = valid & (tgt == xp)
            flux_out = torch.where(exact, self.flux, torch.nan)
            if self.errors is not None:
                err_out = torch.where(exact, self.errors, torch.nan)
        else:
            # Carry the preceding coordinate across an invalid position so searchsorted sees a
            # sorted grid. The original validity mask still disallows using that sample.
            ordered = torch.where(finite_grid, xp, -torch.inf).cummax(-1).values
            if bool((finite_grid & (xp < ordered)).any()):
                raise ValueError(
                    "Epoch grid coordinates must be non-decreasing along the last axis"
                )
            first = torch.where(finite_grid, xp, torch.inf).amin(-1, keepdim=True)
            first = torch.where(torch.isfinite(first), first, 1.0)
            ordered = torch.where(torch.isfinite(ordered), ordered, first - 1)
            i, t, inside, _ = _interp(tgt, ordered, self.flux)
            left, right = i - 1, i
            u = 1.0 - t
            inside = (
                inside & (valid.gather(-1, left) | (u == 0)) & (valid.gather(-1, right) | (t == 0))
            )
            f = torch.where(valid, self.flux, 0.0)
            flux_out = torch.where(
                inside, u * f.gather(-1, left) + t * f.gather(-1, right), torch.nan
            )
            if self.errors is not None:
                e = torch.where(valid, self.errors, 0.0)
                left_error = (u * e.gather(-1, left)).masked_fill(~inside, 1.0)
                right_error = t * e.gather(-1, right)
                err_out = torch.where(inside, torch.hypot(left_error, right_error), torch.nan)
        return XPEpochSpectra(
            flux=flux_out,
            grid=tgt,
            errors=err_out,
            source_id=self.source_id,
            transit_id=self.transit_id,
            time=self.time,
            sample_mask=torch.isfinite(flux_out),
            ccd_proc_flags=self.ccd_proc_flags,
            ccd_info_flags=self.ccd_info_flags,
            crowding_flag=self.crowding_flag,
            quality_mask=self.quality_mask,
            release=self.release,
        )

    def group_by_source(self) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None, Tensor]:
        """Pack irregular transit counts into ``[S, M_max, ...]`` padded tensors.

        Returns ``(unique_source_id, flux_pad, errors_pad, time_pad, valid_pad)``,
        sorted by ``source_id`` (and ``time`` within each source when present).
        """
        if self.source_id is None:
            raise ValueError("source_id is required to group epoch spectra by source")
        sid = self.source_id
        if self.time is not None:
            if self.time.dim() > 1 and self.time.shape[1] > 1:
                t_key = torch.where(
                    torch.isfinite(self.time[:, 0]), self.time[:, 0], self.time[:, 1]
                )
            elif self.time.dim() > 1:
                t_key = self.time[:, 0]
            else:
                t_key = self.time
            order = torch.argsort(t_key, stable=True)
            order = order[torch.argsort(sid[order], stable=True)]
        else:
            order = torch.argsort(sid, stable=True)

        sid_s = sid[order]
        unique_sid, counts = torch.unique_consecutive(sid_s, return_counts=True)
        s_count = unique_sid.numel()
        m_max = int(counts.max().item()) if s_count else 0

        starts = counts.cumsum(0) - counts
        group_idx = torch.repeat_interleave(torch.arange(s_count, device=sid.device), counts)
        within_idx = torch.arange(sid_s.numel(), device=sid.device) - starts[group_idx]

        flux_s = self.flux[order]
        valid_s = self.valid_mask()[order]
        flux_pad = flux_s.new_full((s_count, m_max, *flux_s.shape[1:]), torch.nan)
        flux_pad[group_idx, within_idx] = flux_s

        valid_pad = valid_s.new_zeros((s_count, m_max, *valid_s.shape[1:]))
        valid_pad[group_idx, within_idx] = valid_s

        err_pad = None
        if self.errors is not None:
            err_s = self.errors[order]
            err_pad = err_s.new_full((s_count, m_max, *err_s.shape[1:]), torch.nan)
            err_pad[group_idx, within_idx] = err_s

        time_pad = None
        if self.time is not None:
            time_s = self.time[order]
            time_pad = time_s.new_full((s_count, m_max, *time_s.shape[1:]), torch.nan)
            time_pad[group_idx, within_idx] = time_s

        return unique_sid, flux_pad, err_pad, time_pad, valid_pad

    def mean_flux(
        self,
        *,
        weights: str = "inverse_variance",
        target_grid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Vectorized per-source coadd ``(unique_source_id, mean_flux, mean_error)``.

        Transits are resampled onto ``target_grid`` when provided. Otherwise,
        finite coordinates at each sample index and photometer must agree to
        within 1e-5 pseudo-wavelength units across transits.
        """
        spectra = self.resample(target_grid) if target_grid is not None else self
        spectra._common_grid()
        return spectra._coadd(weights)

    def _common_grid(self) -> Tensor:
        if self.grid.ndim == 1:
            return self.grid
        if len(self) == 0:
            return self.grid.new_full(self.flux.shape[1:], torch.nan)
        grid = self._sample_grid()
        finite = torch.isfinite(grid)
        low = torch.where(finite, grid, torch.inf).amin(dim=0)
        high = torch.where(finite, grid, -torch.inf).amax(dim=0)
        present = torch.isfinite(low)
        if not ((high - low).abs().le(1e-5) | ~present).all():
            raise ValueError("Epoch pseudo-wavelength grids differ. Supply target_grid to coadd.")
        return torch.where(present, low, torch.nan)

    def _coadd(self, weights: str) -> tuple[Tensor, Tensor, Tensor | None]:
        if self.source_id is None:
            raise ValueError("source_id is required to compute per-source mean flux")
        if weights not in ("inverse_variance", "uniform"):
            raise ValueError(f"weights must be 'inverse_variance' or 'uniform', got {weights!r}")
        unique_sid, inv = torch.unique(self.source_id, sorted=True, return_inverse=True)
        valid = self.valid_mask()
        shape = (unique_sid.numel(), *self.flux.shape[1:])
        idx = inv.view(-1, *([1] * (self.flux.ndim - 1))).expand_as(self.flux)
        w = valid.to(self.flux.dtype)
        error_scale = None
        inverse = weights == "inverse_variance" and self.errors is not None
        if inverse:
            # Per source and pixel, (min(error) / error)^2 is bounded by one.
            errors = self.errors
            error_scale = errors.new_full(shape, torch.inf).scatter_reduce_(
                0, idx, torch.where(valid, errors, torch.inf), reduce="amin"
            )
            scaled = torch.where(valid, error_scale[inv], 0.0) / errors.masked_fill(~valid, 1.0)
            w = scaled.square()
        w_sum = self.flux.new_zeros(shape).scatter_add_(0, idx, w)
        has_data = w_sum > 0
        safe_w = w_sum.masked_fill(~has_data, 1.0)
        flux = self.flux.masked_fill(~valid, 0.0)
        mean_f = self.flux.new_zeros(shape).scatter_add_(0, idx, (w / safe_w[inv]) * flux)
        mean_f = mean_f.masked_fill(~has_data, torch.nan)
        mean_e = None
        if error_scale is not None:
            mean_e = (error_scale / safe_w.sqrt()).masked_fill(~has_data, torch.nan)
        elif self.errors is not None:
            errors = self.errors.masked_fill(~valid, 0.0)
            error_scale = errors.new_zeros(shape).scatter_reduce_(0, idx, errors, reduce="amax")
            scaled = errors / error_scale.masked_fill(~has_data, 1.0)[inv]
            squared = errors.new_zeros(shape).scatter_add_(0, idx, scaled.square())
            norm = squared.masked_fill(~has_data, 1.0).sqrt()
            mean_e = (error_scale * (norm / safe_w)).masked_fill(~has_data, torch.nan)
        return unique_sid, mean_f, mean_e

    def to_sampled(
        self, *, weights: str = "inverse_variance", target_grid: Tensor | None = None
    ) -> Sampled:
        """Coadd transits per source (or wrap grid) as :class:`Sampled`."""
        ep = self.resample(target_grid) if target_grid is not None else self
        if ep.flux.dim() == 3:
            raise ValueError("to_sampled expects 2D [T, G] flux; slice a band or pass merged flux")
        if ep.source_id is None:
            valid = ep.valid_mask()
            flux_v = torch.where(valid, ep.flux, torch.nan)
            err_v = None if ep.errors is None else torch.where(valid, ep.errors, torch.nan)
            return Sampled(ep.grid, flux_v, err_v)
        grid = ep._common_grid()
        if len(ep) and not torch.isfinite(grid).all():
            raise ValueError("Epoch pseudo-wavelength grid is incomplete. Supply target_grid.")
        _, mf, me = ep._coadd(weights)
        return Sampled(grid, mf, me)

    @classmethod
    def _from_column_store(
        cls,
        cols: set[str],
        n: int,
        get_arr,
        get_pylist,
        get_scalar,
        grid=None,
        *,
        device=None,
        dtype: torch.dtype | None = None,
        release: str = "dr4",
    ) -> XPEpochSpectra:
        dtype = resolve_dtype(device, dtype)
        has_bp_rp = "bp_flux" in cols or "rp_flux" in cols
        if has_bp_rp:
            bp_flux = get_arr("bp_flux") if "bp_flux" in cols else None
            rp_flux = get_arr("rp_flux") if "rp_flux" in cols else None
            width = max(arr.shape[-1] for arr in (bp_flux, rp_flux) if arr is not None)

            def stack_bands(bp, rp):
                arrays = []
                for arr in (bp, rp):
                    if arr is None:
                        arrays.append(np.full((n, width), np.nan, dtype=np.float64))
                    elif arr.shape[-1] < width:
                        arrays.append(
                            np.pad(
                                arr,
                                ((0, 0), (0, width - arr.shape[-1])),
                                constant_values=np.nan,
                            )
                        )
                    else:
                        arrays.append(arr)
                return np.stack(arrays, axis=1)

            flux_np = stack_bands(bp_flux, rp_flux)
            err_np = (
                stack_bands(
                    get_arr("bp_flux_error") if "bp_flux_error" in cols else None,
                    get_arr("rp_flux_error") if "rp_flux_error" in cols else None,
                )
                if ("bp_flux_error" in cols or "rp_flux_error" in cols)
                else None
            )
            if grid is None and ("bp_pseudo_wavelength" in cols or "rp_pseudo_wavelength" in cols):
                grid_np = stack_bands(
                    get_arr("bp_pseudo_wavelength") if "bp_pseudo_wavelength" in cols else None,
                    get_arr("rp_pseudo_wavelength") if "rp_pseudo_wavelength" in cols else None,
                )
                grid_t = as_tensor(grid_np, dtype=dtype, device=device)
            elif grid is not None:
                grid_t = as_tensor(grid, dtype=dtype, device=device)
            else:
                grid_t = torch.arange(flux_np.shape[-1], dtype=dtype, device=device)
        else:
            flux_np = get_arr("flux")
            err_np = get_arr("flux_error") if "flux_error" in cols else None
            if grid is not None:
                grid_t = as_tensor(grid, dtype=dtype, device=device)
            elif "wavelength" in cols:
                grid_t = from_host(get_arr("wavelength"), dtype=dtype, device=device, copy=False)
            else:
                grid_t = torch.arange(flux_np.shape[-1], dtype=dtype, device=device)

        sample_mask = None
        if has_bp_rp and ("bp_masked_samples" in cols or "rp_masked_samples" in cols):
            m_bp = (
                _masked_indices_to_mask(get_pylist("bp_masked_samples"), (n, flux_np.shape[-1]))
                if "bp_masked_samples" in cols
                else np.full((n, flux_np.shape[-1]), "bp_flux" in cols, dtype=bool)
            )
            m_rp = (
                _masked_indices_to_mask(get_pylist("rp_masked_samples"), (n, flux_np.shape[-1]))
                if "rp_masked_samples" in cols
                else np.full((n, flux_np.shape[-1]), "rp_flux" in cols, dtype=bool)
            )
            sample_mask = torch.as_tensor(
                np.stack([m_bp, m_rp], axis=1), dtype=torch.bool, device=device
            )

        def _opt(name: str, dt, np_dt, missing):
            if name not in cols:
                return None
            return from_host(get_scalar(name, np_dt, missing), dtype=dt, device=device)

        def _pair(b_col: str, r_col: str, dt, np_dt, missing):
            if b_col in cols or r_col in cols:
                columns = [
                    get_scalar(name, np_dt, missing)
                    if name in cols
                    else np.full(n, missing, dtype=np_dt)
                    for name in (b_col, r_col)
                ]
                arr = np.stack(columns, axis=1)
                return as_tensor(arr, dtype=dt, device=device)
            return None

        time_t = _pair("bp_obs_time", "rp_obs_time", dtype, np.float64, np.nan)
        if time_t is None and ("obs_time" in cols or "time" in cols):
            time_t = _opt("obs_time" if "obs_time" in cols else "time", dtype, np.float64, np.nan)

        crowd = _pair("bp_crowding_flag", "rp_crowding_flag", torch.bool, bool, False)
        if crowd is None and "crowding_flag" in cols:
            crowd = _opt("crowding_flag", torch.bool, bool, False)

        return cls(
            flux=from_host(flux_np, dtype=dtype, device=device, copy=False),
            grid=grid_t,
            errors=None
            if err_np is None
            else from_host(err_np, dtype=dtype, device=device, copy=False),
            source_id=_opt("source_id", torch.int64, np.int64, -1),
            transit_id=_opt("transit_id", torch.int64, np.int64, -1),
            time=time_t,
            sample_mask=sample_mask,
            ccd_proc_flags=_pair(
                "bp_ccd_proc_flags", "rp_ccd_proc_flags", torch.int64, np.int64, 0
            ),
            ccd_info_flags=_pair(
                "bp_ccd_info_flags", "rp_ccd_info_flags", torch.int64, np.int64, 0
            ),
            crowding_flag=crowd,
            quality_mask=_opt("quality_mask", torch.bool, bool, False),
            release=release,
        )

    @classmethod
    def from_dataframe(
        cls,
        df,
        grid=None,
        *,
        device=None,
        dtype: torch.dtype | None = None,
        release: str = "dr4",
    ) -> XPEpochSpectra:
        """Construct from a Gaia DR4 ``xp_epoch_spectrum``-style DataFrame."""
        return cls._from_column_store(
            set(df.columns),
            len(df),
            lambda c: _df_array_col(df[c]),
            lambda c: df[c].tolist(),
            lambda c, np_dt, missing: _df_scalar_col(df[c], np_dt, missing),
            grid=grid,
            device=device,
            dtype=dtype,
            release=release,
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        grid=None,
        *,
        device=None,
        dtype: torch.dtype | None = None,
        release: str = "dr4",
    ) -> XPEpochSpectra:
        """Construct from a Parquet ``xp_epoch_spectrum`` file."""
        table = pq.read_table(path)
        return cls._from_column_store(
            set(table.column_names),
            table.num_rows,
            lambda c: _arrow_list_to_numpy(table[c]),
            lambda c: table[c].to_pylist(),
            lambda c, np_dt, missing: _arrow_scalar_col(table[c], np_dt, missing),
            grid=grid,
            device=device,
            dtype=dtype,
            release=release,
        )


def _loaded_epoch_rows(spectra: Mapping[int, list[EpochSpectrum]]) -> pd.DataFrame:
    transits = {}
    band_columns = ("bp_epoch_spectrum", "rp_epoch_spectrum")
    for source, epochs in spectra.items():
        if not isinstance(source, (int, np.integer)) or isinstance(source, (bool, np.bool_)):
            raise TypeError("Loaded epoch spectra must have integer source ID keys")
        if not isinstance(epochs, (list, tuple)):
            raise TypeError(
                f"Expected a list or tuple of EpochSpectrum objects for source {source}"
            )
        for epoch in epochs:
            if not isinstance(epoch, EpochSpectrum):
                raise TypeError(f"Expected EpochSpectrum objects for source {source}")
            key = int(source), int(epoch.transit_id)
            bands = transits.setdefault(key, [None, None])
            if bands[epoch.xp] is not None:
                raise ValueError(
                    f"Duplicate {epoch.xp.name} spectrum for source {source}, transit {key[1]}"
                )
            bands[epoch.xp] = epoch
    original = (
        [key for key in spectra.transit_keys if key[0] in spectra]
        if isinstance(spectra, EpochSpectra)
        else []
    )
    recorded = set(original)
    keys = original + [key for key in transits if key not in recorded]
    return pd.DataFrame(
        [(*key, *transits.get(key, (None, None))) for key in keys],
        columns=["source_id", "transit_id", *band_columns],
    )


def evaluate_aij(
    input_data,
    calibration_libraries: Mapping,
    username: str | None = None,
    password: str | None = None,
    credentials_file: str | Path | None = None,
    *,
    full: bool = False,
    recover_non_nominal: bool = False,
    disable_info: bool = False,
    archive_server: str = DEFAULT_ARCHIVE_SERVER,
    device=None,
    dtype: torch.dtype | None = None,
    return_tensors: bool = False,
) -> pd.DataFrame:
    """Evaluate the DR4 instrument response and its PWL grid for each transit and band.

    Accepts Archive tables and source selections or the mapping returned by
    `load_epoch_spectra`. Use `return_tensors=True` for device-native matrices.
    """
    del disable_info
    dtype = resolve_dtype(device, dtype)
    if isinstance(input_data, (str, Path)) and Path(input_data).suffix.lower() == ".avro":
        input_data = load_epoch_spectra_from_avro(input_data)
    loaded = isinstance(input_data, Mapping)
    if loaded:
        data = _loaded_epoch_rows(input_data)
    else:
        data = _read_epoch_rows(
            input_data,
            username=username,
            password=password,
            credentials_file=credentials_file,
            archive_server=archive_server,
        )
    columns = [
        "source_id",
        "transit_id",
        "bp_a_ij",
        "bp_pwl_neighbour",
        "rp_a_ij",
        "rp_pwl_neighbour",
    ]
    rows = []
    used_bands = {}
    for row in data.to_dict("records"):
        epochs = (
            [row[key] for key in ("bp_epoch_spectrum", "rp_epoch_spectrum") if row[key] is not None]
            if loaded
            else _records_for_row(row)
        )
        matrices = [None] * 4
        for epoch in epochs:
            prefix = epoch.xp.name.lower()
            library = calibration_libraries.get(epoch.xp, calibration_libraries.get(prefix))
            if library is None:
                raise ValueError(f"No calibration library provided for photometer {epoch.xp.name}")
            calibration = library.get_calibration_for_epoch_spectrum(epoch)
            if (
                calibration is None
                and recover_non_nominal
                and epoch.window_class == XpWindowClass.ONE_D
                and epoch.gate != CcdGate.NONE
            ):
                calibration = library.get_calibration(
                    epoch.obmt, epoch.fov, epoch.row, XpWindowClass.TWO_D, epoch.gate
                )
            if calibration is None:
                warnings.warn(
                    f"No matching calibration for {epoch.xp.name} transit {epoch.transit_id}",
                    stacklevel=2,
                )
                continue
            response = _epoch_response(
                epoch, library.model, calibration, device=device, dtype=dtype
            )
            if response is None:
                warnings.warn(
                    f"No regular pseudo-wavelength grid for transit {epoch.transit_id}",
                    stacklevel=2,
                )
                continue
            matrix, neighbours = response
            if not return_tensors:
                matrix, neighbours = (
                    matrix.detach().cpu().numpy(),
                    neighbours.detach().cpu().numpy(),
                )
            start = 2 * epoch.xp
            matrices[start : start + 2] = matrix, neighbours
            used_bands[prefix] = library
        rows.append((int(row["source_id"]), int(row["transit_id"]), *matrices))
    result = pd.DataFrame(rows, columns=columns)
    if full:
        result = result.join(data.drop(columns=["source_id", "transit_id"]))
    result.attrs.update(
        data_release="DR4",
        recover_non_nominal=recover_non_nominal,
        evaluated_bands=sorted(used_bands),
        calibration_libraries={
            band: library.source_path.name
            for band, library in used_bands.items()
            if getattr(library, "source_path", None) is not None
        },
    )
    return result


def evaluate_design(
    data: pd.DataFrame,
    *,
    disable_info: bool = False,
    device=None,
    dtype: torch.dtype | None = None,
    return_tensors: bool = False,
) -> pd.DataFrame:
    """Add DR4 internal designs on the neighbour grids produced by `evaluate_aij`.

    Design evaluation works in bounded chunks. The returned matrices still
    occupy memory on the requested device when ``return_tensors=True``.
    """
    del disable_info
    if device is not None:
        dtype = resolve_dtype(device, dtype)
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    required = ["bp_pwl_neighbour", "rp_pwl_neighbour"]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    def evaluate_column(band, column):
        matrices = [None] * len(data)
        positions, pwls = [], []
        samples = 0

        def evaluate(pwl):
            design = internal_design(pwl, band, release="dr4")
            return design if return_tensors else design.detach().cpu()

        def flush():
            if pwls:
                design = evaluate(torch.cat(pwls))
                for position, matrix in zip(positions, design.split([pwl.numel() for pwl in pwls])):
                    matrices[position] = matrix if return_tensors else matrix.numpy()
                positions.clear()
                pwls.clear()

        for index, value in enumerate(data[column]):
            if isinstance(value, Tensor):
                pwl = move_tensor(value, device, resolve_dtype(device or value.device, dtype))
            else:
                array = _epoch_array(value)
                if array is None:
                    continue
                pwl = as_tensor(array, device=device, dtype=resolve_dtype(device, dtype))
            if pwl.ndim != 1:
                raise ValueError(f"{column} row {index} must contain a one-dimensional grid")
            if samples + pwl.numel() > _EPOCH_DESIGN_CHUNK:
                flush()
                samples = 0
            if pwl.numel() > _EPOCH_DESIGN_CHUNK:
                matrix = torch.cat([evaluate(chunk) for chunk in pwl.split(_EPOCH_DESIGN_CHUNK)])
                matrices[index] = matrix if return_tensors else matrix.numpy()
            else:
                positions.append(index)
                pwls.append(pwl)
                samples += pwl.numel()
        flush()
        return matrices

    output = data.copy()
    for band, column in zip(("bp", "rp"), required):
        output[f"{band}_design"] = evaluate_column(band, column)
    output.attrs["data_release"] = "DR4"
    return output
