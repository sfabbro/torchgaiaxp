"""Fit internal XP source models to DR4 epoch samples using the instrument response."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ._epoch_model import _epoch_response
from ._tensor import as_tensor, matmul, move_tensor, resolve_dtype
from .basis import bspline

if TYPE_CHECKING:
    from ._epoch_model import EpochSpectrum


@dataclass
class BSplineBasis:
    """Shared knots and degree for B-spline bases evaluated in pseudo-wavelength."""

    knots: Tensor
    degree: int

    @property
    def n_bases(self) -> int:
        return len(self.knots) - self.degree - 1

    def evaluate(self, pwl: Tensor, epoch: EpochSpectrum | None = None) -> Tensor:
        pwl = _sampling_tensor(pwl)
        knots = as_tensor(self.knots, device=pwl.device, dtype=pwl.dtype)
        if self.degree < 0 or self.n_bases <= self.degree or knots.ndim != 1:
            raise ValueError("A B-spline basis requires at least 2 * degree + 2 knots")
        eye = torch.eye(self.n_bases, device=pwl.device, dtype=pwl.dtype)
        values = bspline(pwl, knots, eye, self.degree)
        return values if values.ndim < 2 else values.mT


@dataclass
class TopHatBasis:
    """Half-open top-hat functions over adjacent knot intervals."""

    knots: Tensor

    @property
    def n_bases(self) -> int:
        return len(self.knots) - 1

    def evaluate(self, pwl: Tensor, epoch: EpochSpectrum | None = None) -> Tensor:
        pwl = _sampling_tensor(pwl)
        knots = as_tensor(self.knots, device=pwl.device, dtype=pwl.dtype)
        return ((pwl >= knots[:-1, None]) & (pwl < knots[1:, None])).to(pwl.dtype)


@dataclass
class ScaledBasis:
    """Adapt PWL-only bases with a known, optional scale for each epoch."""

    bases: BSplineBasis | TopHatBasis
    scale: Callable[[EpochSpectrum | None], float] | None = None

    @property
    def n_bases(self) -> int:
        return self.bases.n_bases

    def evaluate(self, pwl: Tensor, epoch: EpochSpectrum | None = None) -> Tensor:
        values = self.bases.evaluate(pwl)
        return values if self.scale is None else values * self.scale(epoch)


@dataclass
class ConcatenatedBasis:
    """Stack several epoch bases for a joint linear fit."""

    components: Sequence[BSplineBasis | TopHatBasis | ScaledBasis]

    @property
    def n_bases(self) -> int:
        return sum(component.n_bases for component in self.components)

    def evaluate(self, pwl: Tensor, epoch: EpochSpectrum | None = None) -> Tensor:
        return torch.cat([component.evaluate(pwl, epoch) for component in self.components])


@dataclass
class SourceEpochData:
    """Instrument-convolved design with rows indexed by epoch and sample."""

    design_matrix: Tensor
    target_flux: Tensor
    epoch_index: Tensor
    sample_index: Tensor
    epochs: list[EpochSpectrum]


def _sampling_tensor(pwl) -> Tensor:
    if isinstance(pwl, Tensor):
        return as_tensor(
            pwl, dtype=resolve_dtype(pwl.device, pwl.dtype if pwl.is_floating_point() else None)
        )
    return torch.as_tensor(pwl, dtype=torch.float64)


def _weighted_system(data: SourceEpochData, weights: Tensor | None) -> tuple[Tensor, Tensor]:
    design, target = data.design_matrix, data.target_flux
    if weights is None:
        return design, target
    weights = as_tensor(weights, device=design.device, dtype=design.dtype)
    return design * weights[:, None], target * weights


class LinearSourceModel:
    """Fit one set of coefficients shared across transits with given epoch bases."""

    def __init__(self, bases, coefficients: Tensor | None = None):
        self.bases = bases
        self.coefficients = coefficients

    @property
    def n_bases(self) -> int:
        return self.bases.n_bases

    def basis_values(self, pwl: Tensor, epoch: EpochSpectrum | None = None) -> Tensor:
        return self.bases.evaluate(pwl, epoch)

    def fit(self, source_data: SourceEpochData, weights: Tensor | None = None) -> None:
        design, target = _weighted_system(source_data, weights)
        self.coefficients = torch.linalg.pinv(design) @ target

    def apply(self, source_data: SourceEpochData) -> Tensor:
        if self.coefficients is None:
            raise ValueError("Fit the source model before evaluating it")
        design = source_data.design_matrix
        coefficients = move_tensor(torch.as_tensor(self.coefficients), design.device, design.dtype)
        return design @ coefficients

    def sample(self, pwl, epoch: EpochSpectrum | None = None) -> Tensor:
        if self.coefficients is None:
            raise ValueError("Fit the source model before evaluating it")
        coefficients = _sampling_tensor(self.coefficients)
        pwl = move_tensor(torch.as_tensor(pwl), coefficients.device, coefficients.dtype)
        return coefficients @ self.basis_values(pwl, epoch)


class EpochScaledBasesModel(LinearSourceModel):
    """Fit a shared spectral shape with one nonnegative amplitude per transit.

    Alternating weighted least squares estimates the coefficients and amplitudes.
    The amplitudes have unit mean, fixing their common scale ambiguity.
    """

    def __init__(
        self,
        bases,
        n_epochs: int | None = None,
        coefficients: Tensor | None = None,
        scales: Tensor | None = None,
        *,
        max_iterations: int = 100,
        tolerance: float = 1e-10,
    ):
        super().__init__(bases, coefficients)
        self.n_epochs = n_epochs
        self.scales = scales
        self.epochs: list[EpochSpectrum] | None = None
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        if self.max_iterations < 1 or self.tolerance <= 0:
            raise ValueError("max_iterations and tolerance must be positive")

    def fit(self, source_data: SourceEpochData, weights: Tensor | None = None) -> None:
        design, target = _weighted_system(source_data, weights)
        index = source_data.epoch_index
        count = len(source_data.epochs)
        if self.n_epochs is not None and self.n_epochs != count:
            raise ValueError(f"Expected {self.n_epochs} epochs, got {count}")
        scales = (
            target.new_ones(count)
            if self.scales is None
            else move_tensor(torch.as_tensor(self.scales), target.device, target.dtype)
        )
        if (
            scales.shape != (count,)
            or not bool(torch.isfinite(scales).all())
            or not bool((scales >= 0).all())
        ):
            raise ValueError("Initial scales must be finite, nonnegative and specified per epoch")
        if not bool((scales > 0).any()):
            raise ValueError("At least one initial scale must be positive")
        finfo = torch.finfo(target.dtype)
        tolerance = max(self.tolerance, 4 * finfo.eps)
        for _ in range(self.max_iterations):
            coefficients = torch.linalg.pinv(design * scales[index, None]) @ target
            predicted = design @ coefficients
            numerator = torch.zeros_like(scales).scatter_add(0, index, predicted * target)
            denominator = torch.zeros_like(scales).scatter_add(0, index, predicted.square())
            updated = torch.where(
                denominator > 0, numerator / denominator.clamp_min(finfo.tiny), scales
            )
            updated = updated.clamp_min(0)
            updated = updated / updated.mean().clamp_min(finfo.tiny)
            converged = torch.max(torch.abs(scales - updated)) <= tolerance
            scales = updated
            if converged:
                break
        self.coefficients = torch.linalg.pinv(design * scales[index, None]) @ target
        self.scales, self.epochs, self.n_epochs = scales, source_data.epochs, count

    def apply(self, source_data: SourceEpochData) -> Tensor:
        if self.scales is None:
            raise ValueError("Fit the epoch-scaled model before evaluating it")
        flux = super().apply(source_data)
        scales = move_tensor(torch.as_tensor(self.scales), flux.device, flux.dtype)
        return flux * scales[source_data.epoch_index]

    def sample(self, pwl, epoch: EpochSpectrum | None = None) -> Tensor:
        if self.scales is None or self.epochs is None:
            raise ValueError("Fit the epoch-scaled model before evaluating it")
        if epoch not in self.epochs:
            raise ValueError("Select an epoch used to fit the model")
        flux = super().sample(pwl, epoch)
        scales = move_tensor(torch.as_tensor(self.scales), flux.device, flux.dtype)
        return flux * scales[self.epochs.index(epoch)]


class SourceUpdate:
    """Fit a source model after propagating each transit through its calibration."""

    def __init__(
        self,
        epoch_spectra: list[EpochSpectrum],
        model: LinearSourceModel,
        calibrations,
        min_samples_per_epoch: int = 1,
        min_num_epochs: int = 1,
        *,
        device=None,
        dtype: torch.dtype | None = None,
    ):
        if min_samples_per_epoch < 1 or min_num_epochs < 1:
            raise ValueError("Minimum sample and epoch counts must be positive")
        self.epoch_spectra = epoch_spectra
        self.model = model
        self.calibrations = calibrations
        self.min_samples_per_epoch = min_samples_per_epoch
        self.min_num_epochs = min_num_epochs
        self.device, self.dtype = device, resolve_dtype(device, dtype)
        self._source_data = None

    def get_source_data(self) -> SourceEpochData | None:
        return self._source_data

    def solve(self, weighted: bool = True) -> SourceEpochData:
        columns = ([], [], [], [], [])
        epochs = []
        options = {"device": self.device, "dtype": self.dtype}
        for epoch in self.epoch_spectra:
            library = self.calibrations.get(epoch.xp, self.calibrations.get(epoch.xp.name.lower()))
            calibration = (
                None if library is None else library.get_calibration_for_epoch_spectrum(epoch)
            )
            if calibration is None:
                warnings.warn(
                    f"No matching calibration for {epoch.xp.name} transit {epoch.transit_id}",
                    stacklevel=2,
                )
                continue
            valid = ~epoch.outlier_mask & np.isfinite(epoch.pwl) & np.isfinite(epoch.flux)
            if weighted:
                valid &= np.isfinite(epoch.flux_error) & (epoch.flux_error > 0)
            indices = np.flatnonzero(valid)
            if indices.size < self.min_samples_per_epoch:
                continue

            response = _epoch_response(epoch, library.model, calibration, **options)
            if response is None:
                warnings.warn(
                    f"No regular pseudo-wavelength grid for transit {epoch.transit_id}",
                    stacklevel=2,
                )
                continue
            matrix, neighbours = response
            design = matmul(matrix, self.model.basis_values(neighbours, epoch).mT)
            sample_index = torch.as_tensor(indices, device=self.device)
            values = (
                design[sample_index],
                as_tensor(epoch.flux[indices], **options),
                torch.full_like(sample_index, len(epochs)),
                sample_index,
                as_tensor(epoch.flux_error[indices], **options),
            )
            for column, value in zip(columns, values):
                column.append(value)
            epochs.append(epoch)

        if len(epochs) < self.min_num_epochs:
            raise ValueError(
                f"Only {len(epochs)} epochs survived filtering, expected {self.min_num_epochs}"
            )
        design, flux, epoch_index, sample_index, errors = (torch.cat(col) for col in columns)
        source = SourceEpochData(design, flux, epoch_index, sample_index, epochs)
        self.model.fit(source, errors.reciprocal() if weighted else None)
        self._source_data = source
        return source
