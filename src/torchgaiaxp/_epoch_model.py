"""DR4 XP epoch records and instrument calibration.

The calibration layout and model equations follow GaiaXPy 3.0
(DPAC, CU5, DPCI, BSD-3-Clause; see LICENSE-GAIAXPY).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor

from ._tensor import as_tensor, check_mps_device, matmul
from .basis import bspline


def _transit_obmt_ns(transit_id: int | Tensor) -> int | Tensor:
    return 204800 * ((transit_id >> 17) & 0x000003FFFFFFFFFF)


def _transit_fov_index(transit_id: int | Tensor) -> int | Tensor:
    return (transit_id >> 15) & 1


def _transit_ccd_row(transit_id: int | Tensor) -> int | Tensor:
    return (transit_id >> 12) & 7


class XpType(IntEnum):
    BP = 0
    RP = 1


class Fov(IntEnum):
    PRECEDING = 0
    FOLLOWING = 1


class CcdRow(IntEnum):
    ROW1 = 1
    ROW2 = 2
    ROW3 = 3
    ROW4 = 4
    ROW5 = 5
    ROW6 = 6
    ROW7 = 7


class XpWindowClass(IntEnum):
    ONE_D = 0
    TWO_D = 1


class CcdGate(IntEnum):
    GATE05 = 0
    GATE07 = 1
    GATE09 = 2
    GATE11 = 3
    NONE = 4


@dataclass(frozen=True, eq=False)
class EpochSpectrum:
    """A partially calibrated spectrum for one photometer and transit."""

    transit_id: int
    xp: XpType
    window_class: XpWindowClass
    gate: CcdGate
    ac_win_centre: float
    ac_ce: float
    ac_rate: float
    obs_ars: float
    pwl: np.ndarray
    flux: np.ndarray
    flux_error: np.ndarray
    masked_samples: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = {name: np.asarray(getattr(self, name)) for name in ("pwl", "flux", "flux_error")}
        if any(arr.ndim != 1 for arr in arrays.values()):
            raise ValueError("pwl, flux and flux_error must be one-dimensional")
        if len({arr.size for arr in arrays.values()}) != 1:
            raise ValueError("pwl, flux and flux_error must have the same length")
        for name, arr in arrays.items():
            object.__setattr__(self, name, arr)
        if self.masked_samples is not None:
            masked = np.asarray(self.masked_samples, dtype=np.int64)
            if masked.ndim != 1 or ((masked < 0) | (masked >= self.pwl.size)).any():
                raise ValueError("masked_samples must contain valid sample indices")
            object.__setattr__(self, "masked_samples", masked)

    @property
    def al_ce(self) -> float:
        return self.obs_ars - 30.0

    @property
    def obmt(self) -> int:
        """On-board mission time in nanoseconds, as used by calibration selectors."""
        return _transit_obmt_ns(int(self.transit_id))

    @property
    def fov(self) -> Fov:
        return Fov(_transit_fov_index(int(self.transit_id)))

    @property
    def row(self) -> CcdRow:
        return CcdRow(_transit_ccd_row(int(self.transit_id)))

    @property
    def outlier_mask(self) -> np.ndarray:
        mask = np.zeros(self.pwl.size, dtype=bool)
        if self.masked_samples is not None:
            mask[self.masked_samples] = True
        return mask


@dataclass(frozen=True, eq=False)
class LsqSolution:
    degrees_of_freedom: int
    number_of_parameters: int
    number_of_measurements: int
    number_of_rejected_measurements: int
    standard_deviation: float
    chi_squared: float
    parameters: np.ndarray


@dataclass(frozen=True, eq=False)
class Calibration:
    obmt_min: int
    obmt_max: int
    fov: Fov
    row: CcdRow
    window_class: XpWindowClass
    gate: CcdGate
    solution: LsqSolution


@dataclass
class InstrumentModel:
    """Compute the epoch response matrix using calibrated neighbour and AL bases."""

    n_neighbour_samples_per_side: int
    neighbour_sample_location_in_sample_width: np.ndarray
    neighbour_basis_knots: np.ndarray
    al_basis_knots: np.ndarray
    al_basis_order: int
    ref_pwl: float
    ac_polynomial_degree: int
    ref_ac_coord: float
    al_flux_loss_ce_polynomial_degree: int
    ac_flux_loss_ce_polynomial_degree: int
    ac_flux_loss_ac_rate_polynomial_degree: int
    ac_ce_clamping_min: float
    ac_ce_clamping_max: float

    def __post_init__(self) -> None:
        locations = np.asarray(self.neighbour_sample_location_in_sample_width, dtype=np.float64)
        if locations.shape != (self.n_neighbour_samples_per_side,) or locations.size < 2:
            raise ValueError("Expected at least two neighbour locations per side")
        if not np.isfinite(locations).all() or locations[0] <= 0 or np.any(np.diff(locations) <= 0):
            raise ValueError(
                "Neighbour sample locations must be finite, strictly positive, "
                "and strictly increasing"
            )
        self.smallest_step_in_sample_width = float(np.diff(locations).min())
        if self.smallest_step_in_sample_width > 1.0:
            raise ValueError("Smallest neighbour step must be at most 1.0 sample width")
        inv_step = 1.0 / self.smallest_step_in_sample_width
        stride = round(inv_step)
        if stride < 1 or not math.isclose(inv_step, stride, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                "Inverse of smallest neighbour step must be close to a positive integer"
            )
        self.max_num_of_neighbours_in_one_sample_width = stride
        mirrored = np.concatenate((-locations[::-1], [0.0], locations))
        nb_knots = np.asarray(self.neighbour_basis_knots, dtype=np.float64)
        self._nb_values = (mirrored[:, None] >= nb_knots[:-1]) & (mirrored[:, None] < nb_knots[1:])
        self._edge_width = locations[-1] * stride
        self._col_offset = self._edge_width + mirrored * stride

    def get_all_neighbour_samples_pwls(self, pwls: Tensor) -> Tensor:
        """Return the response column coordinates for a regular PWL lattice."""
        pwls = torch.as_tensor(pwls)
        check_mps_device(pwls.device)
        if pwls.ndim != 1 or pwls.numel() < 2:
            raise ValueError(
                "Instrument evaluation requires at least two pseudo-wavelength samples"
            )
        interval = (pwls[-1] - pwls[0]) / (pwls.numel() - 1)
        step = interval * self.smallest_step_in_sample_width
        offset = self._edge_width
        samples = torch.arange(pwls.numel(), dtype=pwls.dtype, device=pwls.device)
        nominal = pwls[0] + samples * interval
        tolerance = 4.0 * np.finfo(np.float32).eps * pwls.abs().amax()
        regular = (pwls.diff() > 0).all() & ((pwls - nominal).abs() <= tolerance).all()
        span = float(torch.where(regular, (pwls[-1] - pwls[0]) / step, torch.nan))
        if not math.isfinite(span) or span <= 0:
            raise ValueError(
                "Instrument evaluation requires a regular, increasing pseudo-wavelength grid"
            )
        size = math.floor(span + 1.5 + 2 * offset)
        return pwls[0] + (torch.arange(size, device=pwls.device, dtype=pwls.dtype) - offset) * step

    def evaluate(
        self,
        calibration: Calibration,
        pwls: Tensor,
        ac_pos: float,
        al_ce: float,
        ac_ce: float,
        ac_rate: float,
    ) -> Tensor:
        """Evaluate the response from an internal pseudo-wavelength grid to transit samples."""
        pwls = torch.as_tensor(
            pwls, dtype=pwls.dtype if isinstance(pwls, Tensor) else torch.float64
        )
        neighbour_grid = self.get_all_neighbour_samples_pwls(pwls)
        kwargs = {"device": pwls.device, "dtype": pwls.dtype}
        degree = self.al_basis_order - 1
        knots = torch.as_tensor(self.al_basis_knots, **kwargs) - self.ref_pwl
        n_al = knots.numel() - self.al_basis_order
        n_nb = self._nb_values.shape[1]
        polynomial_sizes = (
            self.ac_polynomial_degree + 1,
            self.al_flux_loss_ce_polynomial_degree + 1,
            self.ac_flux_loss_ce_polynomial_degree + 1,
            self.ac_flux_loss_ac_rate_polynomial_degree + 1,
        )
        params = torch.as_tensor(calibration.solution.parameters, **kwargs)
        expected = math.prod((n_nb, n_al, *polynomial_sizes))
        if params.numel() != expected:
            raise ValueError(f"Expected {expected} calibration parameters, got {params.numel()}")
        ac_ce = torch.as_tensor(ac_ce, **kwargs).clamp(
            self.ac_ce_clamping_min, self.ac_ce_clamping_max
        )
        values = (ac_pos - self.ref_ac_coord, al_ce, ac_ce, ac_rate)
        powers = [
            torch.as_tensor(value, **kwargs) ** torch.arange(size, device=pwls.device)
            for value, size in zip(values, polynomial_sizes)
        ]
        parameters = params.reshape(n_nb, n_al, *polynomial_sizes)
        coefficients = torch.einsum("nakxyz,k,x,y,z->na", parameters, *powers)
        al = bspline(pwls - self.ref_pwl, knots, torch.eye(n_al, **kwargs), degree)
        neighbour = matmul(torch.as_tensor(self._nb_values, **kwargs), coefficients)
        contributions = matmul(al, neighbour.T)
        stride = self.max_num_of_neighbours_in_one_sample_width
        sample_index = torch.arange(pwls.numel(), **kwargs)
        offsets = torch.as_tensor(self._col_offset, **kwargs)
        columns = (sample_index[:, None] * stride + offsets).round().long()
        return pwls.new_zeros((pwls.numel(), neighbour_grid.numel())).scatter(
            1, columns, contributions
        )


def _epoch_response(epoch, model, calibration, *, device=None, dtype=torch.float64):
    """Evaluate one response, preserving the lattice indices of missing coordinates."""
    original = epoch.pwl
    present = np.isfinite(original)
    indices = np.flatnonzero(present)
    if indices.size < 2:
        return None
    known = original[indices]
    step = float(known[-1] - known[0]) / int(indices[-1] - indices[0])
    if step <= 0 or np.any(np.diff(known) <= 0):
        return None
    nominal = float(known[0]) + (np.arange(original.size) - indices[0]) * step
    # Allow the rounding of the Archive's single-precision coordinates.
    tolerance = 4.0 * np.finfo(np.float32).eps * float(np.abs(known).max())
    if np.any(np.abs(known - nominal[indices]) > tolerance):
        return None
    sampling = original if present.all() else np.where(present, original, nominal)
    pwl = as_tensor(sampling, device=device, dtype=dtype)
    matrix = model.evaluate(
        calibration,
        pwl,
        ac_pos=epoch.ac_win_centre,
        al_ce=epoch.al_ce,
        ac_ce=epoch.ac_ce,
        ac_rate=epoch.ac_rate,
    )
    return matrix, model.get_all_neighbour_samples_pwls(pwl)


_SELECTORS = ("fov", "row", "window_class", "gate")
_BOUNDS = ("obmt_min", "obmt_max")
_SOLUTION_STATS = (
    "degrees_of_freedom",
    "number_of_parameters",
    "number_of_measurements",
    "number_of_rejected_measurements",
    "standard_deviation",
    "chi_squared",
)
_MODEL_ARRAYS = (
    "neighbour_sample_location_in_sample_width",
    "neighbour_basis_knots",
    "al_basis_knots",
)


def _hdf5():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Loading DR4 epoch calibrations requires the epoch extra. "
            "Install it with: python -m pip install 'torchgaiaxp[epoch]'"
        ) from exc
    return h5py


@dataclass
class CalibrationLibrary:
    """Calibration records and an instrument model for one photometer."""

    xp: XpType
    model: InstrumentModel
    calibrations: list[Calibration] = field(default_factory=list)
    _index: (
        dict[tuple[Fov, CcdRow, XpWindowClass, CcdGate], tuple[list[int], list[Calibration], bool]]
        | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _index_key: tuple[int, int] | None = field(default=None, init=False, repr=False, compare=False)

    def _ensure_index(
        self,
    ) -> dict[
        tuple[Fov, CcdRow, XpWindowClass, CcdGate], tuple[list[int], list[Calibration], bool]
    ]:
        key = (id(self.calibrations), len(self.calibrations))
        if self._index is not None and self._index_key == key:
            return self._index
        buckets: dict[tuple[Fov, CcdRow, XpWindowClass, CcdGate], list[Calibration]] = {}
        for cal in self.calibrations:
            selector = (cal.fov, cal.row, cal.window_class, cal.gate)
            buckets.setdefault(selector, []).append(cal)
        index = {}
        for selector, cals in buckets.items():
            ordered = sorted(cals, key=lambda cal: cal.obmt_min)
            starts = [cal.obmt_min for cal in ordered]
            disjoint = all(
                ordered[i].obmt_max <= ordered[i + 1].obmt_min for i in range(len(ordered) - 1)
            )
            index[selector] = (starts, ordered if disjoint else cals, disjoint)
        self._index = index
        self._index_key = key
        return index

    def get_calibration(
        self, obmt: int, fov: Fov, row: CcdRow, window_class: XpWindowClass, gate: CcdGate
    ) -> Calibration | None:
        entry = self._ensure_index().get((fov, row, window_class, gate))
        if entry is None:
            return None
        starts, cals, disjoint = entry
        if disjoint:
            pos = bisect_right(starts, obmt) - 1
            if pos < 0:
                return None
            cal = cals[pos]
            return cal if obmt < cal.obmt_max else None
        return next((cal for cal in cals if cal.obmt_min <= obmt < cal.obmt_max), None)

    def get_calibration_for_epoch_spectrum(
        self, epoch_spectrum: EpochSpectrum
    ) -> Calibration | None:
        epoch = epoch_spectrum
        return self.get_calibration(
            epoch.obmt, epoch.fov, epoch.row, epoch.window_class, epoch.gate
        )


_LAZY_PARAM_CACHE_SIZE = 256


class LazyCalibrationLibrary:
    """One photometer's DR4 HDF5 calibrations, reading fitted parameters on demand."""

    def __init__(self, path: str | Path, xp: XpType):
        self.xp = XpType(xp)
        self.source_path = Path(path).resolve()
        self._file = _hdf5().File(self.source_path, "r")
        self._param_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        try:
            group = self._file[self.xp.name]
            model = group["instrument_model"]
            self.model = InstrumentModel(
                **dict(model.attrs), **{name: np.asarray(model[name]) for name in _MODEL_ARRAYS}
            )
            records = group["calibrations"]
            self._parameters = records["parameters"]
            self._fields = {
                name: np.asarray(records[name]) for name in (*_BOUNDS, *_SOLUTION_STATS)
            }
            selectors = np.column_stack([records[name][:] for name in _SELECTORS])
            starts = self._fields["obmt_min"]
            ends = self._fields["obmt_max"]
            if self._parameters.ndim != 2 or self._parameters.shape[0] != starts.size:
                raise ValueError(
                    "HDF5 calibration parameters must have shape [records, parameters]"
                )
            order = np.lexsort((starts, *selectors.T[::-1]))
            grouped = selectors[order]
            splits = np.flatnonzero((np.diff(grouped, axis=0) != 0).any(axis=1)) + 1
            self._lookup = {}
            for indices in np.split(order, splits):
                if not indices.size:
                    continue
                bucket_starts = starts[indices]
                bucket_ends = ends[indices]
                disjoint = bool(np.all(bucket_ends[:-1] <= bucket_starts[1:]))
                stored_indices = indices if disjoint else np.sort(indices)
                self._lookup[tuple(selectors[indices[0]])] = (
                    bucket_starts if disjoint else starts[stored_indices],
                    stored_indices,
                    disjoint,
                )
        except Exception:
            self.close()
            raise

    def _read_parameters(self, index: int) -> np.ndarray:
        cached = self._param_cache.get(index)
        if cached is not None:
            self._param_cache.move_to_end(index)
            return cached.copy()
        params = np.asarray(self._parameters[index])
        self._param_cache[index] = params
        if len(self._param_cache) > _LAZY_PARAM_CACHE_SIZE:
            self._param_cache.popitem(last=False)
        return params.copy()

    def get_calibration(
        self, obmt: int, fov: Fov, row: CcdRow, window_class: XpWindowClass, gate: CcdGate
    ) -> Calibration | None:
        match = self._lookup.get((fov, row, window_class, gate))
        if match is None:
            return None
        starts, indices, disjoint = match
        fields = self._fields
        ends = fields["obmt_max"]
        if disjoint:
            pos = int(np.searchsorted(starts, obmt, side="right")) - 1
            if pos < 0:
                return None
            index = int(indices[pos])
            if obmt >= ends[index]:
                return None
        else:
            index = next(
                (int(idx) for idx in indices if fields["obmt_min"][idx] <= obmt < ends[idx]),
                None,
            )
            if index is None:
                return None
        solution = LsqSolution(
            **{name: fields[name][index].item() for name in _SOLUTION_STATS},
            parameters=self._read_parameters(index),
        )
        return Calibration(
            int(fields["obmt_min"][index]),
            int(ends[index]),
            fov,
            row,
            window_class,
            gate,
            solution,
        )

    def get_calibration_for_epoch_spectrum(
        self, epoch_spectrum: EpochSpectrum
    ) -> Calibration | None:
        epoch = epoch_spectrum
        return self.get_calibration(
            epoch.obmt, epoch.fov, epoch.row, epoch.window_class, epoch.gate
        )

    def close(self) -> None:
        if hasattr(self, "_param_cache"):
            self._param_cache.clear()
        handle = getattr(self, "_file", None)
        if handle is not None and getattr(handle, "id", None):
            handle.close()

    def __del__(self) -> None:
        with suppress(OSError, RuntimeError, AttributeError):
            self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def load_calibration_libraries(path: str | Path) -> dict[XpType, LazyCalibrationLibrary]:
    """Open the calibration libraries in an ESA PhotPipe auxiliary HDF5 file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration library file not found: {path}")
    h5py = _hdf5()
    if not h5py.is_hdf5(path):
        raise ValueError(f"Expected a DR4 calibration library in HDF5 format, got {path}")
    with h5py.File(path, "r") as handle:
        bands = [XpType[name] for name in ("BP", "RP") if name in handle]
    if not bands:
        raise ValueError(f"No BP or RP calibration libraries in {path}")
    libraries = {}
    try:
        for band in bands:
            libraries[band] = LazyCalibrationLibrary(path, band)
    except Exception:
        for library in libraries.values():
            library.close()
        raise
    return libraries


def write_calibration_libraries_hdf5(
    libraries: Mapping[XpType, CalibrationLibrary], path: str | Path
) -> None:
    """Store in-memory epoch calibrations in the GaiaXPy HDF5 layout."""
    with _hdf5().File(path, "w") as handle:
        for band, library in libraries.items():
            group = handle.create_group(XpType(band).name)
            model = group.create_group("instrument_model")
            for name in InstrumentModel.__dataclass_fields__:
                value = getattr(library.model, name)
                if name in _MODEL_ARRAYS:
                    model.create_dataset(name, data=value)
                else:
                    model.attrs[name] = value
            records = group.create_group("calibrations")
            calibrations = library.calibrations
            for name in (*_BOUNDS, *_SELECTORS):
                records.create_dataset(
                    name,
                    data=np.array([getattr(cal, name) for cal in calibrations], dtype=np.int64),
                )
            for name in _SOLUTION_STATS:
                dtype = np.float64 if name in ("standard_deviation", "chi_squared") else np.int64
                records.create_dataset(
                    name,
                    data=np.array(
                        [getattr(cal.solution, name) for cal in calibrations], dtype=dtype
                    ),
                )
            parameters = (
                np.stack([np.ravel(cal.solution.parameters) for cal in calibrations])
                if calibrations
                else np.empty((0, 0))
            )
            if parameters.size:
                records.create_dataset(
                    "parameters",
                    data=parameters,
                    chunks=(1, parameters.shape[1]),
                    compression="gzip",
                )
            else:
                records.create_dataset("parameters", data=parameters)
