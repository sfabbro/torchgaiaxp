"""Batches of Gaia XP mean spectra in their continuous representation.

:class:`XPSpectra` holds what the archive delivers per source and band
(coefficients, formal errors, correlations, standard deviation, number of
relevant bases, and optional release/provenance identifiers) as tensors on one
device, and is a :class:`Continuous`: call it at any wavelengths, combine it
with other spectra, shift it, integrate it.

GaiaXPy parity: :meth:`calibrate` (absolute sampled spectra), :meth:`convert`
(internal), :meth:`generate` (synthetic photometry, see
:mod:`torchgaiaxp.photometry`), and the Cholesky products
(:mod:`torchgaiaxp.cholesky`).

The merged covariance (``factor``, ``covariance``) is ``F F^T`` with
``F = [w_bp D_bp diag(e_bp) L_bp, w_rp D_rp diag(e_rp) L_rp]``: exact, and its
diagonal equals GaiaXPy's errors and GaiaXPy >=2.2's merged covariance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch
from torch import Tensor

from . import _assets
from ._correction import correct_coefficients
from ._tensor import check_mps_device, from_host, matmul, move_tensor, resolve_dtype
from .continuous import Continuous, Evaluation, _roundoff_variance, _wl
from .design import XPDesign, _default_internal_design

N_BASES = 55
_TRIL_CACHE: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}


def _tril_indices(n: int, device: torch.device) -> tuple[Tensor, Tensor]:
    key = (n, str(device))
    hit = _TRIL_CACHE.get(key)
    if hit is None:
        with torch.inference_mode(False):
            hit = tuple(torch.tril_indices(n, n, offset=-1, device=device))  # type: ignore[assignment]
        _TRIL_CACHE[key] = hit
    return hit


def _infer_matrix_size(packed_len: int) -> int:
    n = int((math.isqrt(1 + 8 * packed_len) + 1) // 2)
    if n * (n - 1) // 2 != packed_len:
        raise ValueError(f"packed length {packed_len} is not n*(n-1)/2 for any integer n")
    return n


def unpack_correlations(packed: Tensor, n: int | None = None) -> Tensor:
    """Archive packed correlations ``[..., n(n-1)/2]`` -> ``[..., n, n]``.

    The strictly lower triangle in ``np.tril_indices(n, -1)`` order; diagonal 1.
    A ``[..., n, n]`` input is returned unchanged.
    """
    if packed.dim() >= 2 and packed.shape[-1] == packed.shape[-2] and (
        n is None or packed.shape[-1] == n
    ):
        return packed
    if n is None:
        n = _infer_matrix_size(packed.shape[-1])
    rows, cols = _tril_indices(n, packed.device)
    if packed.shape[-1] != rows.numel():
        raise ValueError(f"expected {rows.numel()} packed values, got {packed.shape[-1]}")
    matrix = packed.new_zeros((*packed.shape[:-1], n, n))
    matrix[..., rows, cols] = packed
    matrix = matrix + matrix.transpose(-1, -2)
    matrix.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    return matrix


def pack_correlations(covariance: Tensor) -> Tensor:
    """Convert dense covariance ``[..., G, G]`` -> packed lower-triangle correlations."""
    g = covariance.shape[-1]
    rows, cols = _tril_indices(g, covariance.device)
    stdev = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(0.0).sqrt()
    denom = stdev[..., rows] * stdev[..., cols]
    cov_off = covariance[..., rows, cols]
    safe = torch.where(denom != 0, denom, torch.ones_like(denom))
    return torch.where(denom != 0, cov_off / safe, 0.0)


def _has_unequal_band_widths(release: str) -> bool:
    n_bp, n_rp = _assets.n_bases_for_release(release=release)
    return n_bp != n_rp


def _pad_band_data(
    data: Tensor | None, width: int, present: Tensor, *, correlation: bool = False
) -> Tensor | None:
    if data is None:
        return None
    if correlation and data.ndim == 4:
        orig = data.shape[-1]
        padding = (0, width - orig, 0, width - data.shape[-2])
        padded = torch.nn.functional.pad(data, padding)
        if width > orig:
            idx = torch.arange(orig, width, device=padded.device)
            padded[..., idx, idx] = 1.0
        return torch.where(present[..., None, None], padded, torch.nan)
    size = width * (width - 1) // 2 if correlation else width
    padding = (0, size - data.shape[-1])
    return torch.where(present[..., None], torch.nn.functional.pad(data, padding), torch.nan)


def _sample_error(factor: Tensor, scale: float = 1.0) -> Tensor:
    if scale != 1.0:
        return (factor * scale).square().sum(-1).sqrt() / scale
    return factor.square().sum(-1).sqrt()


@dataclass
class XPSpectra(Continuous):
    """``B`` sources. Per-band tensors are ``[B, 2, ...]`` with band order (BP, RP).

    A missing band is NaN in ``coefficients``. ``correlations`` may be packed
    ``[B, 2, N*(N-1)/2]`` or full ``[B, 2, N, N]``.
    """

    coefficients: Tensor
    errors: Tensor | None = None
    correlations: Tensor | None = None
    standard_deviation: Tensor | None = None  # [B, 2]
    n_relevant: Tensor | None = None  # [B, 2]
    source_id: Tensor | None = None  # [B] int64
    solution_id: Tensor | None = None  # [B] int64
    basis_function_id: Tensor | None = None  # [B, 2] int64
    n_parameters: Tensor | None = None  # [B, 2] int64
    truncation: bool = False
    release: str = _assets.DEFAULT_RELEASE
    basis_type: str = "basic"
    input_corrected: bool = False
    # Copies of the same physical spectrum retain its latent noise identity.
    _factor_source: object = field(default_factory=object, repr=False, compare=False)

    def __post_init__(self) -> None:
        shape = self.coefficients.shape
        if len(shape) != 3 or shape[1] != 2:
            raise ValueError("coefficients must have shape [sources, 2, bases]")
        check_mps_device(self.coefficients.device)
        sources, _, bases = shape
        packed = bases * (bases - 1) // 2
        for name, expected in (
            ("errors", (shape,)),
            ("correlations", ((sources, 2, packed), (sources, 2, bases, bases))),
            ("standard_deviation", ((sources, 2),)),
            ("n_relevant", ((sources, 2),)),
            ("source_id", ((sources,),)),
            ("solution_id", ((sources,),)),
            ("basis_function_id", ((sources, 2),)),
            ("n_parameters", ((sources, 2),)),
        ):
            value = getattr(self, name)
            if value is not None and value.shape not in expected:
                shapes = " or ".join(str(tuple(candidate)) for candidate in expected)
                raise ValueError(f"{name} must have shape {shapes}, got {tuple(value.shape)}")

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_batch(
        cls,
        batch,
        device=None,
        dtype=None,
        truncation: bool = False,
        release: str | None = None,
        basis_type: str = "basic",
    ) -> XPSpectra:
        """From :class:`torchgaiaxp.io.XPBatch` (or anything with its fields).

        Host arrays are copied. Tensors already on the requested device and
        dtype are reused, except when DR4 padding is needed.
        """

        target_device = device
        if target_device is None and isinstance(batch.coefficients, Tensor):
            target_device = batch.coefficients.device
        dtype = resolve_dtype(target_device, dtype)

        def t(x, kind=dtype):
            if x is None:
                return None
            if isinstance(x, Tensor):
                return move_tensor(x, target_device, kind)
            return from_host(x, device=target_device, dtype=kind)

        sol_raw = getattr(batch, "solution_id", None)
        bf_raw = getattr(batch, "basis_function_id", None)
        np_raw = getattr(batch, "n_parameters", None)
        resolved_release = _assets.resolve_release(
            solution_id=sol_raw,
            n_parameters=np_raw,
            release=release if release is not None else getattr(batch, "release", None),
        )
        coefficients = t(batch.coefficients)
        errors = t(batch.errors)
        correlations = t(batch.correlations)
        if _has_unequal_band_widths(resolved_release):
            n = coefficients.shape[-1]
            n_bp, n_rp = _assets.n_bases_for_release(release=resolved_release)
            width = max(n_bp, n_rp)
            if n not in (0, n_bp, n_rp):
                raise ValueError(
                    f"{resolved_release.upper()} coefficients must have {n_bp} BP or {n_rp} RP entries"
                )
            if n < width:
                present = torch.isfinite(coefficients).all(-1) & (n > 0)
                coefficients = _pad_band_data(coefficients, width, present)
                errors = _pad_band_data(errors, width, present)
                correlations = _pad_band_data(
                    correlations, width, present, correlation=True
                )
        return cls(
            coefficients=coefficients,
            errors=errors,
            correlations=correlations,
            standard_deviation=t(batch.standard_deviation),
            n_relevant=t(batch.n_relevant, torch.int64),
            source_id=t(batch.source_id, torch.int64),
            solution_id=t(sol_raw, torch.int64),
            basis_function_id=t(bf_raw, torch.int64),
            n_parameters=t(np_raw, torch.int64),
            truncation=truncation,
            release=resolved_release,
            basis_type=basis_type.lower(),
            input_corrected=getattr(batch, "input_corrected", False),
        )

    @classmethod
    def from_dataframe(
        cls,
        df,
        *,
        device=None,
        dtype=None,
        truncation: bool = False,
        release: str | None = None,
        basis_type: str = "basic",
    ) -> XPSpectra:
        """Build directly from a GaiaXPy-style ``pandas.DataFrame``."""
        from .io import from_dataframe

        batch = from_dataframe(df)
        return cls.from_batch(
            batch,
            device=device,
            dtype=dtype,
            truncation=truncation,
            release=release,
            basis_type=basis_type,
        )

    # -- basics ---------------------------------------------------------------
    @property
    def n_bases(self) -> int:
        return int(self.coefficients.shape[-1])

    @property
    def device(self) -> torch.device:
        return self.coefficients.device

    @property
    def dtype(self) -> torch.dtype:
        return self.coefficients.dtype

    def __len__(self) -> int:
        return self.coefficients.shape[0]

    def __getitem__(self, index) -> XPSpectra:
        if isinstance(index, (bool, np.bool_)) or (
            isinstance(index, Tensor) and index.ndim == 0 and index.dtype == torch.bool
        ):
            raise TypeError("scalar boolean indexing is not supported; pass a 1D boolean mask")
        if isinstance(index, (int, np.integer)) or (
            isinstance(index, Tensor)
            and index.ndim == 0
            and not index.is_floating_point()
            and not index.is_complex()
        ):
            i = int(index.item()) if isinstance(index, Tensor) else int(index)
            n = len(self)
            if i < 0:
                i += n
            if not 0 <= i < n:
                raise IndexError(f"index {i} out of range for batch size {n}")
            index = slice(i, i + 1)
        values = {}
        for f in fields(self):
            v = getattr(self, f.name)
            values[f.name] = v[index] if isinstance(v, Tensor) else v
        # An arbitrary index operation can select or reorder different sources.
        values["_factor_source"] = object()
        return XPSpectra(**values)

    def to(self, device=None, dtype=None) -> XPSpectra:
        values = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Tensor):
                v = move_tensor(v, device, dtype if v.is_floating_point() else None)
            values[f.name] = v
        return XPSpectra(**values)

    def truncated(self, truncation: bool = True) -> XPSpectra:
        """GaiaXPy ``truncation=True``: keep the first ``n_relevant`` bases."""
        return replace(self, truncation=truncation)

    def corrected(self) -> XPSpectra:
        """Apply the release's coefficient correction once for repeated evaluations."""
        return self._with_input_correction(True)

    def _with_input_correction(self, enabled: bool) -> XPSpectra:
        if not isinstance(enabled, bool):
            raise TypeError("input_correction must be a bool")
        if not enabled or self.input_corrected:
            return self
        coefficients = correct_coefficients(self.coefficients, self.release)
        if coefficients is self.coefficients:
            return self
        return replace(self, coefficients=coefficients, input_corrected=True)

    @property
    def present(self) -> Tensor:
        """``[B, 2]``: which bands exist."""
        return torch.isfinite(self.coefficients).all(-1)

    # -- linear maps -----------------------------------------------------------
    def _mask(self) -> Tensor | None:
        if not self.truncation or self.n_relevant is None:
            return None
        index = torch.arange(self.n_bases, device=self.device)
        n = self.n_relevant.to(self.device)
        keep = index < n.unsqueeze(-1)
        return torch.where((n > 0).unsqueeze(-1), keep, torch.ones_like(keep))

    def _masked_errors(self) -> Tensor:
        e = self.errors
        active = self.present[..., None]
        mask = self._mask()
        if mask is not None:
            active = active & mask
        if _has_unequal_band_widths(self.release):
            widths = _assets.n_bases_for_release(release=self.release)
            index = torch.arange(self.n_bases, device=self.device)
            active_width = torch.stack([index < width for width in widths])
            active = active & active_width
        return torch.where(active, torch.where(torch.isfinite(e) & (e >= 0), e, torch.nan), 0.0)

    def _corr_matrices(self, active: Tensor | None = None) -> Tensor:
        assert self.correlations is not None
        corr = unpack_correlations(self.correlations, self.n_bases)
        mask = self._mask() if active is None else active
        if mask is not None:
            keep = mask.unsqueeze(-1) & mask.unsqueeze(-2)
            corr = torch.where(keep, corr, 0.0) + torch.diag_embed((~mask).to(corr.dtype))
        return torch.where(torch.isfinite(corr), corr, torch.nan)

    def _coefficient_factor(self) -> tuple[Tensor | None, Tensor | None]:
        """``diag(e) L`` per band ``[B, 2, N, N]`` (or diagonal), truncation applied."""
        if self.errors is None:
            return None, None
        e = self._masked_errors()
        if self.correlations is None:
            return torch.diag_embed(e), None
        # Embed zero-error, missing-band and padded dimensions as an identity.
        corr = self._corr_matrices(e != 0)
        valid = torch.isfinite(corr).all(dim=(-2, -1))
        safe = torch.where(valid[..., None, None], corr, torch.eye(self.n_bases, device=e.device, dtype=e.dtype))
        chol, info = torch.linalg.cholesky_ex(safe)
        failed = (info != 0) | ~valid
        chol = torch.where(failed[..., None, None], torch.nan, chol)
        return e.unsqueeze(-1) * chol, failed

    def _packed_covariance(self) -> Tensor | None:
        """Packed symmetric ``[B, 2, N*(N+1)//2]`` covariance ``[diag, tril(-1)]``."""
        if self.errors is None or self.correlations is None:
            return None
        e = self._masked_errors()
        n = e.shape[-1]
        rows, cols = _tril_indices(n, e.device)
        corr = self.correlations
        sig_diag = e.square()
        if corr.dim() == 4:
            corr = self._corr_matrices(e != 0)
            valid = torch.isfinite(corr).all(dim=(-2, -1))
            sig_diag = torch.where(valid[..., None], sig_diag * corr.diagonal(dim1=-2, dim2=-1), torch.nan)
            corr = corr[..., rows, cols]
        e_rows, e_cols = e[..., rows], e[..., cols]
        corr = torch.where(torch.isfinite(corr), corr, torch.nan)
        sig_off = torch.where((e_rows != 0) & (e_cols != 0), e_rows * e_cols * corr, 0.0)
        return torch.cat([sig_diag, sig_off], dim=-1)

    def _band_fluxes(self, design: XPDesign) -> Tensor:
        """Per-band flux ``[B, 2, G]`` (or ``[B, 2]`` for 0D grid)."""
        self._require_basis_width(design.design.shape[-1])
        d = design.to(self.device, self.dtype).design  # [2, (B,) G, N] or [2, N]
        scalar = d.dim() == 2
        if scalar:
            d = d.unsqueeze(1)  # [2, 1, N]
        c = torch.where(self.present[..., None], self.coefficients, 0.0)
        mask = self._mask()
        if mask is not None:
            c = torch.where(mask, c, 0.0)
        if d.dim() == 3:
            # Shared grid: batched 2-band GEMM [2, B, N] @ [2, N, G].
            dT = d.transpose(-1, -2)
            if dT.device.type == "mps":
                dT = dT.contiguous()
            c_b = c.transpose(0, 1)
            if c_b.device.type == "mps":
                c_b = c_b.contiguous()
            flux = torch.bmm(c_b, dT).transpose(0, 1)
        else:
            d_b = d.transpose(0, 1)  # [B, 2, G, N]
            flux = matmul(d_b, c.unsqueeze(-1)).squeeze(-1)
        return flux.squeeze(-1) if scalar else flux

    def _require_basis_width(self, width: int) -> None:
        if self.n_bases != width:
            raise ValueError(
                f"The {self.release} design requires {width} coefficients per padded band, "
                f"but the spectra contain {self.n_bases}. Supply a matching release or design."
            )

    def _band_variances(
        self, design: XPDesign, packed_cov: Tensor | None = None
    ) -> Tensor | None:
        """Exact per-band diagonal variance ``[B, 2, G]`` without Cholesky or ``[B, G, N]``."""
        if self.errors is None:
            return None
        des = design.to(self.device, self.dtype)
        d = des.design
        scalar = d.dim() == 2
        if scalar:
            des = replace(des, design=d.unsqueeze(1), merge=des.merge.unsqueeze(1), _packed=None)
            d = des.design
        if self.correlations is None:
            e2 = self._masked_errors().square()  # [B, 2, N]
            if d.dim() == 3:
                d2T = d.square().transpose(-1, -2)
                e2_b = e2.transpose(0, 1)
                if d2T.device.type == "mps":
                    d2T = d2T.contiguous()
                    e2_b = e2_b.contiguous()
                var_b = torch.bmm(e2_b, d2T).transpose(0, 1)
            else:
                var_b = matmul(d.transpose(0, 1).square(), e2.unsqueeze(-1)).squeeze(-1)
        elif d.dim() == 3:
            p = des.packed_basis_products()  # [2, N*(N+1)//2, G]
            sig = packed_cov if packed_cov is not None else self._packed_covariance()
            assert p is not None and sig is not None
            sig_b = sig.transpose(0, 1)
            if sig_b.device.type == "mps":
                sig_b = sig_b.contiguous()
            var_b = torch.bmm(sig_b, p).transpose(0, 1)
            n = d.shape[-1]
            magnitude = sig[..., :n].abs().sum(-1, keepdim=True) * p[:, :n].sum(-2)
            var_b = _roundoff_variance(var_b, magnitude)
        else:
            e = self._masked_errors()
            r = self._corr_matrices(e != 0)
            de = d.transpose(0, 1) * e.unsqueeze(-2)
            var_b = (matmul(de, r) * de).sum(-1)
            var_b = _roundoff_variance(var_b, de.abs().sum(-1).square())
        return var_b.squeeze(-1) if scalar else var_b

    def _band_samples(self, design: XPDesign, with_factor: bool):
        """Per-band flux ``[B, 2, G]`` and optional factor ``[B, 2, G, N]``."""
        flux = self._band_fluxes(design)
        factor, failed = None, None
        if with_factor:
            cf, failed = self._coefficient_factor()
            if cf is not None:
                d = design.to(self.device, self.dtype).design
                scalar = d.dim() == 2
                if scalar:
                    d = d.unsqueeze(1)
                if d.dim() == 4 and d.shape[1] == 1:
                    d = d[:, 0]
                b, _, n, _ = cf.shape
                if d.dim() == 3:
                    g = d.shape[1]
                    cf_r = cf.permute(1, 2, 0, 3).contiguous().reshape(2, n, b * n)
                    factor = (
                        torch.bmm(d.contiguous(), cf_r)
                        .view(2, g, b, n)
                        .permute(2, 0, 1, 3)
                        .contiguous()
                    )
                else:
                    g = d.shape[2]
                    d_r = d.contiguous().reshape(2 * b, g, n)
                    cf_r = cf.transpose(0, 1).contiguous().reshape(2 * b, n, n)
                    factor = torch.bmm(d_r, cf_r).view(2, b, g, n).transpose(0, 1).contiguous()
                if scalar:
                    factor = factor.squeeze(-2)
        return flux, factor, failed

    def _merge_weights_and_blank(self, design: XPDesign) -> tuple[Tensor, Tensor]:
        rel = design.release
        rp_low = _assets.band_wl_range("rp", rel)[0]
        bp_high = _assets.band_wl_range("bp", rel)[1]
        grid = move_tensor(design.grid, self.device, self.dtype)
        w = move_tensor(design.merge, self.device, self.dtype)
        if grid.ndim == 0:
            grid = grid.unsqueeze(0)
            w = w.unsqueeze(1)
        w = w.unsqueeze(1) if w.ndim == 2 else w
        present = self.present
        both = present.all(-1)
        weight = torch.where(both[:, None, None], w.transpose(0, 1), present[:, :, None].to(w.dtype))
        only_bp = present[:, 0] & ~present[:, 1]
        only_rp = present[:, 1] & ~present[:, 0]
        blank = (only_rp[:, None] & (grid <= rp_low)) | (only_bp[:, None] & (grid >= bp_high))
        return weight, blank | ~present.any(-1, keepdim=True)

    def _project_sample_covariance(
        self, design: XPDesign, indices: Tensor, *, merged: bool, scale: float = 1.0
    ) -> tuple[Tensor, Tensor]:
        """Project the original correlation matrix for sources that lack a Cholesky factor."""
        subset = self[indices]
        des = design.to(self.device, self.dtype)
        if des.grid.ndim == 2 and des.grid.shape[0] != 1:
            des = replace(
                des, grid=des.grid[indices], design=des.design[:, indices], merge=des.merge[:, indices]
            )
        d = des.design
        if d.ndim == 2:
            d = d.unsqueeze(1)
        d = d.unsqueeze(0) if d.ndim == 3 else d.transpose(0, 1)
        errors = subset._masked_errors()
        corr = subset._corr_matrices(errors != 0)
        valid = torch.isfinite(errors).all(-1) & torch.isfinite(corr).all(dim=(-2, -1))
        e = torch.where(valid[..., None], errors, 0.0)
        corr = torch.where(valid[..., None, None], corr, 0.0)
        de = (d * scale) * e.unsqueeze(-2)
        if not merged:
            covariance = matmul(matmul(de, corr), de.transpose(-1, -2))
            usable = (subset.present & valid)[..., None, None]
            return torch.where(usable, covariance, torch.nan), de.abs().sum(-1).square()

        weight, blank = subset._merge_weights_and_blank(des)
        de = de * weight.unsqueeze(-1)
        left = matmul(de, corr).transpose(1, 2).flatten(-2)
        right = de.transpose(1, 2).flatten(-2)
        covariance = matmul(left, right.transpose(-1, -2))
        blank = blank | ((weight != 0) & ~valid[..., None]).any(dim=1)
        covariance = torch.where(blank.unsqueeze(-1) | blank.unsqueeze(-2), torch.nan, covariance)
        return covariance, de.abs().sum(-1).square().sum(dim=1)

    def _sample_covariance(
        self, design: XPDesign, factor: Tensor, failed: Tensor | None, *,
        merged: bool, scale: float = 1.0
    ) -> tuple[Tensor, Tensor]:
        scalar = design.grid.ndim == 0
        if scalar:
            factor = factor.unsqueeze(-2)
        def covariance_from_factor(values: Tensor) -> Tensor:
            scaled = values * scale if scale != 1.0 else values
            covariance = matmul(scaled, scaled.transpose(-1, -2))
            return (covariance / scale) / scale if scale != 1.0 else covariance

        indices = None if failed is None else (failed & self.present).any(-1).nonzero().flatten()
        if indices is not None and indices.numel() > 0:
            # Catalogue precision can make the coefficient correlations indefinite.
            # Propagate them exactly for affected sources, without altering the model.
            safe_factor = factor.index_fill(0, indices, 0.0)
            direct, magnitude = self._project_sample_covariance(
                design, indices, merged=merged, scale=scale
            )
            variance = _roundoff_variance(direct.diagonal(dim1=-2, dim2=-1), magnitude)
            exact_error = variance.sqrt() / scale
            covariance = covariance_from_factor(safe_factor)
            covariance = covariance.index_copy(0, indices, (direct / scale) / scale)
            error = _sample_error(safe_factor, scale).index_copy(0, indices, exact_error)
        else:
            covariance = covariance_from_factor(factor)
            error = _sample_error(factor, scale)
        return covariance, error.squeeze(-1) if scalar else error

    def _merge_and_blank(
        self,
        design: XPDesign,
        flux_b: Tensor,
        factor_b: Tensor | None = None,
        var_b: Tensor | None = None,
    ) -> Evaluation:
        weight, blank = self._merge_weights_and_blank(design)
        scalar = design.grid.ndim == 0
        if scalar:
            flux_b = flux_b.unsqueeze(-1)
            if factor_b is not None:
                factor_b = factor_b.unsqueeze(-2)
            if var_b is not None:
                var_b = var_b.unsqueeze(-1)
        flux = (weight * torch.where(weight != 0, flux_b, 0.0)).sum(1)
        flux = torch.where(blank, torch.nan, flux)
        f = None
        terms = None
        if factor_b is not None:
            w = weight.unsqueeze(-1)
            f = w * torch.where(w != 0, factor_b, 0.0)
            f = torch.cat([f[:, 0], f[:, 1]], dim=-1)
            f = torch.where(blank.unsqueeze(-1), torch.nan, f)
            terms = {self._factor_source: f}
        v = None
        if var_b is not None:
            v = (weight.square() * torch.where(weight != 0, var_b, 0.0)).sum(1)
            v = torch.where(blank, torch.nan, v)
        if scalar:
            flux = flux.squeeze(-1)
            if f is not None:
                f = f.squeeze(-2)
                terms = {self._factor_source: f}
            if v is not None:
                v = v.squeeze(-1)
        return Evaluation(flux, f, v, terms)

    def evaluate_design(
        self,
        design: XPDesign | Tensor | None = None,
        *,
        factor: bool = True,
        input_correction: bool = True,
    ) -> Evaluation:
        """Merged absolute flux on ``design`` (or wavelengths), GaiaXPy semantics.

        Both bands: blended with the merge weights. One band: that band alone
        (unweighted), NaN where only the missing band would contribute. No band:
        NaN. ``factor`` gives the ``[B, G, 2N]`` covariance factor.
        Apply the bundled DR4 coefficient correction by default.
        """
        if design is None:
            if self.basis_type != "basic":
                raise ValueError(
                    "Non-basic inverse basis functions can only be used with an explicit design or wavelengths"
                )
            design = XPDesign._default(self.device, self.dtype, release=self.release)
        elif not isinstance(design, XPDesign):
            design = XPDesign.absolute(
                move_tensor(_wl(design), self.device, self.dtype),
                release=self.release,
                basis_type=self.basis_type,
            )
        if design.kind != "absolute":
            raise ValueError("evaluate_design needs an absolute design; use convert() for internal")
        if design.release != self.release:
            raise ValueError(f"Design release {design.release!r} conflicts with spectra {self.release!r}")
        xp = self._with_input_correction(input_correction)
        flux_b, factor_b, _ = xp._band_samples(design, factor)
        return self._merge_and_blank(design, flux_b, factor_b=factor_b)

    # Continuous interface: evaluate at arbitrary wavelengths [G] or [B, G].
    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        wl = move_tensor(_wl(wavelength), self.device, self.dtype)
        return self.evaluate_design(wl, factor=uncertainty)

    def band(self, band: str, wavelength, *, input_correction: bool = True) -> Tensor:
        """One band's own reconstruction ``[B, G]`` with no merge and no blanking
        (its bases evaluated everywhere the response is positive). Missing bands
        return NaN."""
        from .basis import _check_band, absolute_design

        self._require_basis_width(max(_assets.n_bases_for_release(release=self.release)))
        b = _check_band(band)
        wl = move_tensor(_wl(wavelength), self.device, self.dtype)
        scalar = wl.dim() == 0
        if scalar:
            wl = wl.unsqueeze(0)
        i = 0 if b == "bp" else 1
        d = absolute_design(
            wl, b, weight=torch.ones_like(wl), release=self.release, basis_type=self.basis_type
        )
        width = d.shape[-1]
        xp = self._with_input_correction(input_correction)
        c = torch.nan_to_num(xp.coefficients[:, i, :width])
        mask = self._mask()
        if mask is not None:
            c = torch.where(mask[:, i, :width], c, 0.0)
        out = matmul(d, c.unsqueeze(-1)).squeeze(-1) if d.dim() == 3 else matmul(c, d.T)
        present = self.present[:, i].unsqueeze(-1)
        out = torch.where(present, out, torch.nan)
        return out.squeeze(-1) if scalar else out

    # -- GaiaXPy entry points --------------------------------------------------
    def calibrate(
        self,
        sampling=None,
        *,
        with_correlation: bool | str = False,
        basis_type: str | None = None,
        input_correction: bool = True,
    ) -> dict[str, Tensor]:
        """GaiaXPy ``calibrate``: ``wavelength``, ``flux``, ``flux_error`` ``[B, G]``
        (W m^-2 nm^-1); with ``with_correlation="factor"`` adds ``factor`` ``[B, G, 2N]``,
        and with ``with_correlation=True`` also adds dense ``covariance`` ``[B, G, G]``.
        A failed coefficient Cholesky factor is NaN. Dense covariance can still
        be propagated directly, with undefined errors where variances are negative.
        Apply the bundled DR4 coefficient correction by default.
        """
        if isinstance(with_correlation, str) and with_correlation != "factor":
            raise ValueError(f"with_correlation must be bool or 'factor', got {with_correlation!r}")
        bt = (basis_type or self.basis_type).lower()
        design = (
            XPDesign._default(self.device, self.dtype, release=self.release)
            if sampling is None
            else XPDesign.absolute(
                move_tensor(_wl(sampling), self.device, self.dtype),
                release=self.release,
                basis_type=bt,
            )
        )
        if sampling is None and bt != "basic":
            raise ValueError("Non-basic inverse basis functions can only be used with explicit sampling")
        grid = design.grid.clone() if sampling is None else design.grid
        # Fluxes in absolute units have very small squared uncertainties in float32.
        scale = 1e20 if self.dtype == torch.float32 else 1.0
        xp = self._with_input_correction(input_correction)
        if with_correlation:
            flux_b, factor_b, failed = xp._band_samples(design, xp.errors is not None)
            ev = self._merge_and_blank(design, flux_b, factor_b=factor_b)
            out: dict[str, Tensor] = {"wavelength": grid, "flux": ev.flux}
            if ev.factor is not None:
                out["factor"] = ev.factor
                if with_correlation == "factor":
                    out["flux_error"] = _sample_error(ev.factor, scale)
                else:
                    out["covariance"], out["flux_error"] = self._sample_covariance(
                        design, ev.factor, failed, merged=True, scale=scale
                    )
            return out

        flux_b = xp._band_fluxes(design)
        variance_design = design.scaled(scale) if scale != 1.0 and self.errors is not None else design
        var_b = xp._band_variances(variance_design)
        ev = self._merge_and_blank(design, flux_b, var_b=var_b)
        out = {"wavelength": grid, "flux": ev.flux}
        if ev.variance is not None:
            out["flux_error"] = ev.error / scale if scale != 1.0 else ev.error
        return out

    def convert(
        self,
        sampling=None,
        *,
        with_correlation: bool | str = False,
        input_correction: bool = True,
    ) -> dict[str, Tensor]:
        """GaiaXPy ``convert``: internal flux per band ``[B, 2, G]`` (e-/s) at
        pseudo-wavelengths (default ``linspace(0, 60, 600)``); ``with_correlation="factor"``
        omits dense ``[B, 2, G, G]`` covariance materialisation.
        Apply the bundled DR4 coefficient correction by default.
        """
        if isinstance(with_correlation, str) and with_correlation != "factor":
            raise ValueError(f"with_correlation must be bool or 'factor', got {with_correlation!r}")
        if sampling is None:
            design = _default_internal_design(self.device, self.dtype, self.release)
            grid = design.grid.clone()
        else:
            design = XPDesign.internal(
                _wl(sampling), device=self.device, dtype=self.dtype, release=self.release
            )
            grid = design.grid
        xp = self._with_input_correction(input_correction)
        present = xp.present if grid.ndim == 0 else xp.present[..., None]
        if with_correlation:
            flux, factor, failed = xp._band_samples(design, xp.errors is not None)
            out: dict[str, Tensor] = {
                "pseudo_wavelength": grid,
                "flux": torch.where(present, flux, torch.nan),
            }
            if factor is not None:
                factor = torch.where(present[..., None], factor, torch.nan)
                out["factor"] = factor
                if with_correlation == "factor":
                    out["flux_error"] = _sample_error(factor)
                else:
                    out["covariance"], out["flux_error"] = self._sample_covariance(
                        design, factor, failed, merged=False
                    )
            return out

        flux = xp._band_fluxes(design)
        var_b = xp._band_variances(design)
        out = {
            "pseudo_wavelength": grid,
            "flux": torch.where(present, flux, torch.nan),
        }
        if var_b is not None:
            var_b = torch.where(present, var_b, torch.nan)
            out["flux_error"] = var_b.sqrt()
        return out

    def generate(self, systems, **kwargs):
        """GaiaXPy ``generate``; see :func:`torchgaiaxp.photometry.generate`."""
        from .photometry import generate

        return generate(self, systems, **kwargs)

    # -- Cholesky convenience methods ------------------------------------------
    def inverse_square_root_covariance(self, band: str) -> Tensor:
        """Inverse Cholesky factor ``[B, N, N]`` for ``'bp'`` or ``'rp'``."""
        from .basis import _check_band
        from .cholesky import inverse_square_root_covariance

        if self.errors is None or self.correlations is None:
            raise ValueError("errors and correlations are required for inverse covariance")
        i = 0 if _check_band(band) == "bp" else 1
        sd = None if self.standard_deviation is None else self.standard_deviation[:, i]
        errors = self.errors[:, i]
        correlations = self.correlations[:, i]
        if _has_unequal_band_widths(self.release):
            n = _assets.n_bases_for_release(band, self.release)
            errors = errors[:, :n]
            correlations = (
                correlations[:, :n, :n] if correlations.ndim == 3
                else correlations[:, : n * (n - 1) // 2]
            )
        return inverse_square_root_covariance(errors, correlations, sd)

    def inverse_covariance(self, band: str) -> Tensor:
        """Inverse coefficient covariance ``[B, N, N]`` for ``'bp'`` or ``'rp'``."""
        w = self.inverse_square_root_covariance(band)
        return matmul(w.transpose(-1, -2), w)

    def chi2(self, band: str, residuals: Tensor) -> Tensor:
        """Batched ``|L^-1 r|^2`` ``[B]`` against ``residuals`` for ``'bp'`` or ``'rp'``."""
        from .cholesky import chi2

        return chi2(self.inverse_square_root_covariance(band), residuals)

    # -- the other direction ---------------------------------------------------
    @classmethod
    def fit(
        cls,
        spectrum: Continuous,
        wavelength=None,
        *,
        rcond: float = 1e-8,
        ridge: float = 0.0,
        device=None,
        dtype=None,
        release: str = _assets.DEFAULT_RELEASE,
        basis_type: str = "basic",
    ) -> XPSpectra:
        """XP-basis view of any spectrum: least-squares coefficients on ``wavelength``.

        Minimises ``sum_lambda (f(lambda) - sum_b w_b D_b c_b)^2`` over both
        bands, per source (nonfinite samples are dropped), by SVD. Sources
        sharing both a wavelength grid and finite-sample mask reuse one SVD.
        """
        rel = _assets.parse_release(release)
        if device is None and isinstance(wavelength, Tensor):
            device = wavelength.device
        dtype = resolve_dtype(device, dtype)
        if wavelength is None:
            bp_lo = _assets.band_wl_range("bp", rel)[0]
            rp_hi = _assets.band_wl_range("rp", rel)[1]
            wavelength = torch.linspace(bp_lo, rp_hi + 30.0, 721, dtype=dtype, device=device)
        design = XPDesign.absolute(
            move_tensor(_wl(wavelength), device, dtype),
            release=rel,
            basis_type=basis_type,
        )
        target = spectrum.evaluate(design.grid, uncertainty=False).flux
        if target.dim() == 1:
            target = target.unsqueeze(0)
        d, w = design.design, design.merge
        n_bp, n_rp = _assets.n_bases_for_release(release=rel)
        weighted = [weight.unsqueeze(-1) * band[..., :n] for weight, band, n in zip(w, d, (n_bp, n_rp), strict=True)]
        a = torch.cat(weighted, dim=-1)  # [G, N_tot] or [B, G, N_tot]
        if a.dim() == 3 and a.shape[0] == 1:
            a = a[0]
        target = move_tensor(target, a.device, a.dtype)
        m = torch.isfinite(target).to(a.dtype)  # [B, G]
        y = m * torch.nan_to_num(target)

        if target.shape[0] == 0:
            c = a.new_empty((0, n_bp + n_rp))
        elif a.dim() == 2 and (target.shape[0] == 1 or bool((m == m[:1]).all())):
            am0 = m[0].unsqueeze(-1) * a  # [G, N_tot]
            u, s, vh = torch.linalg.svd(am0, full_matrices=False)
            smax = s[:1]
            keep = s > rcond * smax
            inv = torch.where(keep, s / (s.square() + ridge * smax.square()), 0.0)
            uty = matmul(y, u)  # [B, K]
            c = matmul(inv * uty, vh)  # [B, N_tot]
        else:
            am = m.unsqueeze(-1) * a  # [B, G, N_tot]
            u, s, vh = torch.linalg.svd(am, full_matrices=False)
            smax = s[..., :1]
            keep = s > rcond * smax
            inv = torch.where(keep, s / (s.square() + ridge * smax.square()), 0.0)
            uty = matmul(u.transpose(-1, -2), y.unsqueeze(-1)).squeeze(-1)
            c = matmul(vh.transpose(-1, -2), (inv * uty).unsqueeze(-1)).squeeze(-1)

        if n_bp == n_rp:
            coeffs = c.reshape(-1, 2, n_bp)
        else:
            n_max = max(n_bp, n_rp)
            coeffs = c.new_zeros((c.shape[0], 2, n_max))
            coeffs[:, 0, :n_bp] = c[:, :n_bp]
            coeffs[:, 1, :n_rp] = c[:, n_bp:]
        return cls(
            coefficients=coeffs,
            n_parameters=torch.tensor([n_bp, n_rp], dtype=torch.int64, device=coeffs.device)
            .expand(len(coeffs), -1),
            release=rel,
            basis_type=basis_type.lower(),
            input_corrected=True,
        )
