"""GaiaXPy's Cholesky products, batched: inverse square root, inverse, chi^2.

As in GaiaXPy, the coefficient covariance here is built from the formal errors
divided by the standard deviation of the least-squares solution,
``Sigma = diag(e / sigma) R diag(e / sigma)``. (Sampled errors use ``e`` itself:
GaiaXPy rescales those by ``sigma`` afterwards, which cancels.) Sources whose
correlation matrix is not positive definite or contains missing values give NaN
where GaiaXPy gives None.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._tensor import check_mps_device, matmul
from .spectrum import unpack_correlations


def inverse_square_root_covariance(
    errors: Tensor, correlations: Tensor, standard_deviation: Tensor | None = None
) -> Tensor:
    """``L^-1 diag(sigma / e)`` ``[..., N, N]`` (GaiaXPy
    ``get_inverse_square_root_covariance_matrix``)."""
    check_mps_device(errors.device)
    if standard_deviation is None:
        e = errors
        valid_e = torch.isfinite(errors).all(-1) & (errors > 0).all(-1)
    else:
        sd_ok = torch.isfinite(standard_deviation) & (standard_deviation > 0)
        safe_sd = torch.where(sd_ok, standard_deviation, torch.ones_like(standard_deviation))
        e = errors / safe_sd.unsqueeze(-1)
        valid_e = (
            sd_ok
            & torch.isfinite(errors).all(-1)
            & (errors > 0).all(-1)
            & torch.isfinite(e).all(-1)
            & (e > 0).all(-1)
        )
    corr = unpack_correlations(correlations, errors.shape[-1])
    valid_corr = torch.isfinite(corr).all((-1, -2))
    finite = valid_e & valid_corr
    eye = torch.eye(corr.shape[-1], dtype=corr.dtype, device=corr.device).expand_as(corr)
    safe_corr = torch.where(valid_corr[..., None, None], corr, eye)
    chol, info = torch.linalg.cholesky_ex(safe_corr)
    valid = (info == 0) & finite
    safe_chol = torch.where((info == 0)[..., None, None], chol, eye)
    l_inv = torch.linalg.solve_triangular(safe_chol, eye, upper=False)
    safe_e = torch.where(valid_e[..., None], e, torch.ones_like(e))
    out = l_inv / safe_e.unsqueeze(-2)
    return torch.where(valid[..., None, None], out, torch.nan)


def inverse_covariance(
    errors: Tensor, correlations: Tensor, standard_deviation: Tensor | None = None
) -> Tensor:
    """``(L^-1 E^-1)^T (L^-1 E^-1)`` (GaiaXPy ``get_inverse_covariance_matrix``)."""
    w = inverse_square_root_covariance(errors, correlations, standard_deviation)
    return matmul(w.transpose(-1, -2), w)


def chi2(inverse_square_root: Tensor, residuals: Tensor) -> Tensor:
    """``|L^-1 r|^2`` (GaiaXPy ``get_chi2``), batched over leading dimensions."""
    x = matmul(inverse_square_root, residuals.unsqueeze(-1)).squeeze(-1)
    return x.square().sum(-1)
