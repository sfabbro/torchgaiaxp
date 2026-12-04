"""DR4 coefficient correction and its approximate inverse."""

import torch
from torch import Tensor

from . import _assets


def _offsets(first: Tensor, low: Tensor, high: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
    parameter = first.to(high.dtype).clamp(low[0], high[-1]).contiguous()
    row = torch.searchsorted(high, parameter).clamp(max=high.numel() - 1)
    shared_edge = (row + 1 < high.numel()) & (parameter == high[row])
    return delta[row], shared_edge.any()


def correct_coefficients(coefficients: Tensor, release: str, *, inverse: bool = False) -> Tensor:
    """Correct padded sampled-coefficient vectors shaped ``[B, 2, N]``.

    Offsets depend on the first coefficient of each band. In inverse mode, retry
    from the original coefficients if subtraction changes the selected bin.
    """
    if release == _assets.DEFAULT_RELEASE or not _assets.instrument_meta(release).get("input_correction"):
        return coefficients

    result, checks = [], []
    kw = {"device": coefficients.device, "release": release}
    lookup_dtype = coefficients.dtype if coefficients.device.type == "mps" else torch.float64
    for band, coeff in zip(_assets.BANDS, coefficients.unbind(1), strict=True):
        key = f"input_correction/{band}"
        low = _assets.tensor("instrument", f"{key}/min", dtype=lookup_dtype, **kw)
        high = _assets.tensor("instrument", f"{key}/max", dtype=lookup_dtype, **kw)
        delta = _assets.tensor("instrument", f"{key}/offsets", dtype=coeff.dtype, **kw)
        n = delta.shape[-1]
        if coeff.shape[-1] < n:
            raise ValueError(
                f"{band} coefficients have width {coeff.shape[-1]}, "
                f"but {release} input correction requires at least {n}"
            )
        first = coeff[:, 0]
        missing = torch.isnan(coeff).all(-1)
        checks.append((~torch.isfinite(first) & ~missing).any())

        active_coeff = coeff[:, :n]
        offset, boundary = _offsets(first, low, high, delta)
        if inverse:
            offset, inverse_boundary = _offsets(first - offset[:, 0], low, high, delta)
            boundary = boundary | inverse_boundary
            corrected = active_coeff - offset
        else:
            corrected = active_coeff + offset
        checks.append(boundary)
        result.append(torch.cat([corrected, coeff[:, n:]], dim=-1))

    # Read both bands' validation flags in one device-to-host transfer.
    flags = torch.stack(checks).view(-1, 2).tolist()
    for band, (bad_first, shared_edge) in zip(_assets.BANDS, flags, strict=True):
        if bad_first:
            raise ValueError(f"{band} first coefficient must be finite for DR4 input correction")
        if shared_edge:
            raise ValueError(f"DR4 correction bin is ambiguous for {band} at a shared boundary")
    return torch.stack(result, dim=1)
