"""Continuous spectra you can evaluate anywhere and combine.

A :class:`Continuous` is anything that returns flux at the wavelengths you ask
for. XP spectra (:class:`torchgaiaxp.XPSpectra`) are continuous by nature; a
tabulated spectrum at any resolution becomes one through :class:`Sampled`
(linear interpolation, optionally smoothed to a lower resolution first); a
callable or a tensor becomes one through :class:`Function`/:class:`Constant`.

They combine with ``+ - * /`` (and with scalars, tensors and callables), shift
in redshift, and integrate against passbands. Combination is lazy: nothing is
sampled until you evaluate on a grid, so an XP spectrum times an R ~ 20,000
transmission is evaluated on whatever grid the comparison needs.

Uncertainties propagate to first order through every operation:

* ``factor`` ``[..., G, K]`` -- correlated part (XP: the exact covariance
  factor, ``cov = F F^T``); expressions sharing the same XP spectrum combine
  their Jacobians coherently, while independent operands concatenate along ``K``;
* ``variance`` ``[..., G]`` -- independent per-point part (a tabulated
  spectrum's errors; interpolation keeps it diagonal, an approximation).

Shapes: a batch of ``B`` spectra evaluated at ``[G]`` or ``[B, G]`` returns
``[B, G]``; an unbatched one returns ``[G]``. Devices: each operand evaluates on
its own device; operands must share one (``.to()`` moves a whole expression).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor

from ._tensor import as_tensor, matmul, move_tensor


def _roundoff_variance(variance: Tensor, magnitude: Tensor) -> Tensor:
    """Remove negative roundoff only when its projection has a known scale."""
    tolerance = 16 * torch.finfo(variance.dtype).eps * magnitude
    roundoff = (variance < 0) & torch.isfinite(tolerance) & (variance >= -tolerance)
    return torch.where(roundoff, 0.0, variance)


def _factor_norm(x: Tensor, dim: int = -1) -> Tensor:
    """Euclidean norm along ``dim`` without float32 underflow or overflow."""
    if x.dtype == torch.float64 or x.shape[dim] == 0:
        return x.square().sum(dim).sqrt()
    peak = torch.where(torch.isfinite(x), x.abs(), 0.0).amax(dim=dim, keepdim=True)
    scale = torch.where(peak > 0, peak, 1.0)
    return (x / scale).square().sum(dim).sqrt() * scale.squeeze(dim)


@dataclass
class Evaluation:
    flux: Tensor
    factor: Tensor | None = None  # [..., G, K]
    variance: Tensor | None = None  # [..., G]
    _factor_terms: dict[object, Tensor] | None = field(default=None, repr=False, compare=False)
    _variance_std: Tensor | None = field(default=None, repr=False, compare=False)
    _factor_source: object = field(default_factory=object, init=False, repr=False, compare=False)

    def _diag_std(self) -> Tensor | None:
        if self._variance_std is not None:
            return self._variance_std
        if self.variance is None:
            return None
        return torch.where(self.variance >= 0, self.variance, torch.nan).sqrt()

    @property
    def error(self) -> Tensor | None:
        f_err = None if self.factor is None else _factor_norm(self.factor, dim=-1)
        v_err = self._diag_std()
        if f_err is None:
            return v_err
        if v_err is None:
            return f_err
        return torch.hypot(f_err, v_err)

    def covariance(self) -> Tensor | None:
        """Dense ``[..., G, G]``: ``F F^T + diag(variance)``."""
        if self.factor is None and self.variance is None:
            return None
        cov = None
        if self.factor is not None:
            factor = self.factor
            if factor.dtype == torch.float32 and factor.shape[-1] and factor.shape[-2]:
                peak = torch.where(torch.isfinite(factor), factor.abs(), 0.0).amax(
                    dim=(-1, -2), keepdim=True
                )
                peak = torch.where(peak > 0, peak, 1.0)
                normalized = factor / peak
                cov = (matmul(normalized, normalized.transpose(-1, -2)) * peak) * peak
            else:
                cov = matmul(factor, factor.transpose(-1, -2))
        if self.variance is not None:
            diag = torch.diag_embed(self.variance)
            cov = diag if cov is None else cov + diag
        return cov


def _factor_terms_of(ev: Evaluation) -> dict[object, Tensor]:
    if ev._factor_terms is not None:
        return ev._factor_terms
    if ev.factor is not None:
        return {ev._factor_source: ev.factor}
    return {}


def _combine_factor_terms(
    ea: Evaluation,
    eb: Evaluation,
    scale_a: Tensor | float | None,
    scale_b: Tensor | float | None,
    target_shape: tuple[int, ...] | None = None,
) -> tuple[Tensor | None, dict[object, Tensor] | None]:
    ta = _factor_terms_of(ea)
    tb = _factor_terms_of(eb)
    if not ta and not tb:
        return None, None
    merged: dict[object, Tensor] = {}
    for key, fa in ta.items():
        if scale_a is None:
            merged[key] = fa
        elif isinstance(scale_a, Tensor):
            merged[key] = fa * scale_a.unsqueeze(-1)
        else:
            merged[key] = fa * scale_a
    for key, fb in tb.items():
        if scale_b is None:
            sb = fb
        elif isinstance(scale_b, Tensor):
            sb = fb * scale_b.unsqueeze(-1)
        else:
            sb = fb * scale_b
        if key in merged:
            fa = merged[key]
            shape = torch.broadcast_shapes(fa.shape[:-1], sb.shape[:-1])
            merged[key] = fa.expand(*shape, fa.shape[-1]) + sb.expand(*shape, sb.shape[-1])
        else:
            merged[key] = sb
    shapes = [f.shape[:-1] for f in merged.values()]
    if target_shape is not None:
        shapes.append(target_shape)
    shape = torch.broadcast_shapes(*shapes)
    merged = {k: f.expand(*shape, f.shape[-1]) for k, f in merged.items()}
    if len(merged) == 1:
        return next(iter(merged.values())), merged
    cat = torch.cat(list(merged.values()), dim=-1)
    return cat, merged


class Continuous:
    """Base class: implement :meth:`evaluate`; everything else follows."""

    # -- to implement ----------------------------------------------------------
    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        """Flux (and, with ``uncertainty``, its factor/variance) at ``wavelength``."""
        raise NotImplementedError  # pragma: no cover

    def to(self, device=None, dtype=None) -> Continuous:  # pragma: no cover
        raise NotImplementedError

    # -- derived ---------------------------------------------------------------
    def __call__(self, wavelength) -> Tensor:
        return self.evaluate(_wl(wavelength), uncertainty=False).flux

    def sample(self, wavelength) -> Sampled:
        """Freeze onto a grid (keeps flux and the diagonal error)."""
        wl = _wl(wavelength)
        ev = self.evaluate(wl)
        err = ev.error
        return Sampled(wl, ev.flux, err)

    def shift(self, z) -> Continuous:
        """Observed-frame view of a rest-frame spectrum: ``f(lambda / (1 + z))``.

        ``z`` scalar or ``[B]`` (one per spectrum). The flux density is not
        rescaled: multiply by ``1 / (1 + z)`` yourself if you need f_lambda
        conservation.
        """
        return Shifted(self, z)

    def integrate(self, passband: Continuous, wavelength, *, photon: bool = True):
        """Passband-averaged flux ``int f T w / int T w`` on ``wavelength``.

        ``w = lambda`` for photon-counting detectors (``photon=True``), else 1.
        Returns ``(flux, error)`` with shapes ``[...]``; error is ``None`` when
        the spectrum carries no uncertainty. NaN where the spectrum is missing
        over nonzero passband support.
        """
        wl = _wl(wavelength)
        trans = passband.evaluate(wl, uncertainty=False).flux
        wl_t = move_tensor(wl, trans.device, trans.dtype)
        weight = trans * (wl_t if photon else torch.ones_like(wl_t))
        ev = self.evaluate(wl)
        wl_f = move_tensor(wl, ev.flux.device, ev.flux.dtype)
        weight_f = move_tensor(weight, ev.flux.device, ev.flux.dtype)
        norm = torch.trapezoid(weight_f, wl_f, dim=-1)
        active = weight_f != 0
        missing = (active & ~torch.isfinite(ev.flux)).any(-1) | (norm == 0)
        flux = torch.trapezoid(torch.nan_to_num(ev.flux) * weight_f, wl_f, dim=-1) / norm
        flux = torch.where(missing, torch.nan, flux)
        f_err = None
        v_err = None
        q = _trapezoid_weights(wl_f) * weight_f / norm.unsqueeze(-1)  # [..., G]
        if ev.factor is not None:
            missing_f = missing | (active & ~torch.isfinite(ev.factor).all(-1)).any(-1)
            f = (q.unsqueeze(-1) * torch.nan_to_num(ev.factor)).sum(-2)
            f_err = torch.where(missing_f, torch.nan, _factor_norm(f, dim=-1))
        if ev.variance is not None:
            std = ev._diag_std()
            assert std is not None
            valid = torch.isfinite(std) & (std >= 0)
            missing_v = missing | (active & ~valid).any(-1)
            v_terms = q * torch.where(valid, std, 0.0)
            v_err = torch.where(missing_v, torch.nan, _factor_norm(v_terms, dim=-1))
        if f_err is None:
            err = v_err
        elif v_err is None:
            err = f_err
        else:
            err = torch.hypot(f_err, v_err)
        return flux, err

    # -- algebra ---------------------------------------------------------------
    def __add__(self, other):
        return Combined(operator.add, self, as_continuous(other))

    def __radd__(self, other):
        return Combined(operator.add, as_continuous(other), self)

    def __sub__(self, other):
        return Combined(operator.sub, self, as_continuous(other))

    def __rsub__(self, other):
        return Combined(operator.sub, as_continuous(other), self)

    def __mul__(self, other):
        return Combined(operator.mul, self, as_continuous(other))

    def __rmul__(self, other):
        return Combined(operator.mul, as_continuous(other), self)

    def __truediv__(self, other):
        return Combined(operator.truediv, self, as_continuous(other))

    def __rtruediv__(self, other):
        return Combined(operator.truediv, as_continuous(other), self)

    def __neg__(self):
        return Combined(operator.mul, Constant(-1.0), self)


def as_continuous(x) -> Continuous:
    if isinstance(x, Continuous):
        return x
    if callable(x):
        return Function(x)
    return Constant(x)


def _wl(wavelength) -> Tensor:
    if isinstance(wavelength, Tensor):
        if wavelength.is_floating_point():
            return wavelength
        dt = torch.float32 if wavelength.device.type == "mps" else torch.float64
        return wavelength.to(dt)
    return torch.as_tensor(wavelength, dtype=torch.float64)


def _trapezoid_weights(x: Tensor) -> Tensor:
    dx = x.diff(dim=-1)
    w = torch.zeros_like(x)
    w[..., :-1] += 0.5 * dx
    w[..., 1:] += 0.5 * dx
    return w


def _hypot_opt(a: Tensor | None, b: Tensor | None, target_shape: tuple[int, ...]) -> Tensor | None:
    if a is None and b is None:
        return None
    if a is None:
        assert b is not None
        return b.expand(target_shape)
    if b is None:
        return a.expand(target_shape)
    return torch.hypot(a, b).expand(target_shape)


def _combine_add_var(
    ea: Evaluation, eb: Evaluation, target_shape: tuple[int, ...]
) -> tuple[Tensor | None, Tensor | None]:
    if ea.variance is None and eb.variance is None:
        return None, None
    if ea.variance is None:
        assert eb.variance is not None
        std = None if eb._variance_std is None else eb._variance_std.expand(target_shape)
        return eb.variance.expand(target_shape), std
    if eb.variance is None:
        std = None if ea._variance_std is None else ea._variance_std.expand(target_shape)
        return ea.variance.expand(target_shape), std
    sa, sb = ea._diag_std(), eb._diag_std()
    assert sa is not None and sb is not None
    std = torch.hypot(sa, sb).expand(target_shape)
    if std.dtype == torch.float64:
        valid = (ea.variance >= 0) & (eb.variance >= 0)
        var = torch.where(valid, ea.variance + eb.variance, torch.nan).expand(target_shape)
    else:
        var = std.square()
    return var, std


class Combined(Continuous):
    """``op(a, b)`` with first-order propagation of both operands' uncertainty."""

    def __init__(self, op: Callable, a: Continuous, b: Continuous):
        self.op, self.a, self.b = op, a, b

    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        ea = self.a.evaluate(wavelength, uncertainty)
        eb = self.b.evaluate(wavelength, uncertainty)
        fa, fb = ea.flux, eb.flux
        if self.op is operator.add or self.op is operator.sub:
            sign = 1.0 if self.op is operator.add else -1.0
            flux = self.op(fa, fb)
            factor, terms = (
                _combine_factor_terms(ea, eb, None, sign, target_shape=flux.shape)
                if uncertainty
                else (None, None)
            )
            var, var_std = _combine_add_var(ea, eb, flux.shape) if uncertainty else (None, None)
            return Evaluation(flux, factor, var, terms, var_std)
        if self.op is operator.mul:
            flux = fa * fb
            factor, terms = (
                _combine_factor_terms(ea, eb, fb, fa, target_shape=flux.shape)
                if uncertainty
                else (None, None)
            )
            var = var_std = None
            if uncertainty:
                sa = None if ea.variance is None else ea._diag_std() * fb.abs()
                sb = None if eb.variance is None else eb._diag_std() * fa.abs()
                var_std = _hypot_opt(sa, sb, flux.shape)
                var = None if var_std is None else var_std.square()
            return Evaluation(flux, factor, var, terms, var_std)
        if self.op is operator.truediv:
            q = fa / fb
            inv = 1.0 / fb
            scale_b = -q / fb
            factor, terms = (
                _combine_factor_terms(ea, eb, inv, scale_b, target_shape=q.shape)
                if uncertainty
                else (None, None)
            )
            var = var_std = None
            if uncertainty:
                sa = None if ea.variance is None else ea._diag_std() / fb.abs()
                sb = None if eb.variance is None else eb._diag_std() * scale_b.abs()
                var_std = _hypot_opt(sa, sb, q.shape)
                var = None if var_std is None else var_std.square()
            return Evaluation(q, factor, var, terms, var_std)
        raise ValueError(f"unsupported operator {self.op}")

    def to(self, device=None, dtype=None) -> Combined:
        return Combined(self.op, self.a.to(device, dtype), self.b.to(device, dtype))


class Constant(Continuous):
    """A scalar or tensor, constant in wavelength. ``[B]`` broadcasts per spectrum."""

    def __init__(self, value):
        self.value = torch.as_tensor(value)

    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        v = move_tensor(self.value, wavelength.device, wavelength.dtype)
        if v.dim() >= 1 and wavelength.dim() >= 1:
            v = v.unsqueeze(-1)  # [B] -> [B, 1]: one value per spectrum
        return Evaluation(v.expand(*torch.broadcast_shapes(v.shape, wavelength.shape)))

    def to(self, device=None, dtype=None) -> Constant:
        return Constant(move_tensor(self.value, device, dtype))


class Function(Continuous):
    """Any ``f(wavelength) -> flux`` callable (torch ops keep it differentiable)."""

    def __init__(self, fn: Callable[[Tensor], Tensor]):
        self.fn = fn

    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        out = self.fn(wavelength)
        return Evaluation(as_tensor(out, device=wavelength.device, dtype=wavelength.dtype))

    def to(self, device=None, dtype=None) -> Function:
        return self


class Shifted(Continuous):
    def __init__(self, base: Continuous, z):
        self.base, self.z = base, torch.as_tensor(z)

    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        z = move_tensor(self.z, wavelength.device, wavelength.dtype)
        squeeze_scalar = False
        if z.dim() >= 1:
            z = z.unsqueeze(-1)  # [B, 1]: per-spectrum shift
            if wavelength.dim() == 0:
                wavelength = wavelength.unsqueeze(0)
                squeeze_scalar = True
        ev = self.base.evaluate(wavelength / (1.0 + z), uncertainty)
        if squeeze_scalar:
            terms = (
                None
                if ev._factor_terms is None
                else {k: v.squeeze(-2) for k, v in ev._factor_terms.items()}
            )
            return Evaluation(
                ev.flux.squeeze(-1),
                None if ev.factor is None else ev.factor.squeeze(-2),
                None if ev.variance is None else ev.variance.squeeze(-1),
                terms,
                None if ev._variance_std is None else ev._variance_std.squeeze(-1),
            )
        return ev

    def to(self, device=None, dtype=None) -> Shifted:
        return Shifted(self.base.to(device, dtype), move_tensor(self.z, device, dtype))


def _interp(x: Tensor, xp: Tensor, fp: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Batched linear interpolation indices/weights: ``x [..., G]``, ``xp [..., N]``."""
    batch = torch.broadcast_shapes(x.shape[:-1], xp.shape[:-1], fp.shape[:-1])
    xp_b = xp.expand(*batch, xp.shape[-1]).contiguous()
    x_b = x.expand(*batch, x.shape[-1]).contiguous()
    i = torch.searchsorted(xp_b.detach(), x_b.detach()).clamp(1, xp.shape[-1] - 1)
    x0, x1 = xp_b.gather(-1, i - 1), xp_b.gather(-1, i)
    dx = x1 - x0
    safe_dx = torch.where(dx != 0, dx, torch.ones_like(dx))
    t = torch.where(dx != 0, (x_b - x0) / safe_dx, 0.0)
    inside = (
        (x_b >= xp_b[..., :1])
        & (x_b <= xp_b[..., -1:])
        & torch.isfinite(x0)
        & torch.isfinite(x1)
    )
    return i, t, inside, x_b


class Sampled(Continuous):
    """A tabulated spectrum at any resolution: ``wavelength [N]`` or ``[B, N]``.

    Evaluates by linear interpolation, ``fill`` (default NaN) outside its range.
    ``error`` (optional) propagates as an independent per-point variance.
    """

    def __init__(self, wavelength, flux, error=None, *, fill: float = math.nan):
        self.wavelength = _wl(wavelength)
        if self.wavelength.ndim < 1 or self.wavelength.shape[-1] < 2:
            raise ValueError("wavelength must have at least two points")
        options = {"device": self.wavelength.device, "dtype": self.wavelength.dtype}
        self.flux = as_tensor(flux, **options)
        self.error = None if error is None else as_tensor(error, **options)
        self.fill = fill

    def evaluate(self, wavelength: Tensor, uncertainty: bool = True) -> Evaluation:
        wl = move_tensor(wavelength, self.wavelength.device, self.wavelength.dtype)
        squeeze_scalar = wl.dim() == 0
        if squeeze_scalar:
            wl = wl.unsqueeze(0)
        i, t, inside, _ = _interp(wl, self.wavelength, self.flux)
        batch = i.shape[:-1]
        fp = self.flux.expand(*batch, self.flux.shape[-1])
        f0, f1 = fp.gather(-1, i - 1), fp.gather(-1, i)
        interp = torch.where(t == 0, f0, torch.where(t == 1, f1, f0 + t * (f1 - f0)))
        flux = torch.where(inside, interp, self.fill)
        var = None
        var_std = None
        if uncertainty and self.error is not None:
            ep = self.error.expand(*batch, self.error.shape[-1])
            e0, e1 = ep.gather(-1, i - 1), ep.gather(-1, i)
            s0 = torch.where(torch.isfinite(e0) & (e0 >= 0), e0, math.nan)
            s1 = torch.where(torch.isfinite(e1) & (e1 >= 0), e1, math.nan)
            s0 = (1 - t) * torch.where(t != 1, s0, 0.0)
            s1 = t * torch.where(t != 0, s1, 0.0)
            var_std = torch.where(inside, torch.hypot(s0, s1), math.nan)
            var = var_std.square()
        if squeeze_scalar:
            flux = flux.squeeze(-1)
            if var is not None:
                var = var.squeeze(-1)
            if var_std is not None:
                var_std = var_std.squeeze(-1)
        return Evaluation(flux, None, var, _variance_std=var_std)

    def smooth(self, resolution: float, *, oversample: int = 2) -> Sampled:
        """Convolve with a Gaussian LSF of resolving power ``R = lambda / FWHM``.

        Resamples onto a log-uniform grid (``oversample`` points per FWHM at
        least, never coarser than the input) and returns that grid. Use it to
        bring a high-resolution spectrum to XP (R ~ 30-100) or RVS (~11,500).
        """
        if not (math.isfinite(resolution) and resolution > 0):
            raise ValueError("resolution must be finite and positive")
        if not (math.isfinite(oversample) and oversample > 0):
            raise ValueError("oversample must be finite and positive")
        wl = self.wavelength
        if wl.shape[-1] < 2 or not torch.isfinite(wl).all() or (wl <= 0).any():
            raise ValueError("wavelength must contain at least two finite positive points")
        dlnl = torch.diff(torch.log(wl), dim=-1)
        dlnl_in = dlnl.min()
        if float(dlnl_in) <= 0:
            raise ValueError("wavelength must be strictly increasing")
        lo, hi = wl[..., 0].min(), wl[..., -1].max()
        sigma = 1.0 / (resolution * 2.0 * math.sqrt(2.0 * math.log(2.0)))
        step = min(float(dlnl_in), 1.0 / (resolution * oversample))
        span = math.log(float(hi) / float(lo))
        n = max(2, math.ceil(span / step) + 1)
        actual_step = span / (n - 1)
        grid = torch.exp(
            torch.linspace(
                math.log(float(lo)),
                math.log(float(hi)),
                n,
                device=wl.device,
                dtype=wl.dtype,
            )
        )
        grid = torch.cat([lo.reshape(1), grid[1:-1].clamp(min=lo, max=hi), hi.reshape(1)])
        ev = self.evaluate(grid)
        half = math.ceil(4 * sigma / actual_step)
        k = torch.exp(
            -0.5
            * (
                torch.arange(-half, half + 1, device=wl.device, dtype=wl.dtype)
                * actual_step
                / sigma
            )
            ** 2
        )
        k = k / k.sum()
        flux = _convolve(torch.nan_to_num(ev.flux), k)
        good = _convolve(torch.isfinite(ev.flux).to(wl), k)
        flux = torch.where(good > 0.99, flux / good, math.nan)
        err = None
        if ev.variance is not None:
            std = ev._diag_std()
            assert std is not None
            valid_error = torch.isfinite(std) & (std >= 0)
            missing = _convolve((torch.isfinite(ev.flux) & ~valid_error).to(wl), (k > 0).to(wl))
            safe_std = torch.where(valid_error, std, 0.0)
            peak = safe_std.amax(dim=-1, keepdim=True)
            scale = torch.where(peak > 0, peak, 1.0)
            var = _convolve((safe_std / scale).square(), k.square())
            err = torch.where((good > 0.99) & (missing == 0), var.sqrt() * scale / good, math.nan)
        return Sampled(grid, flux, err, fill=self.fill)

    def to(self, device=None, dtype=None) -> Sampled:
        return Sampled(
            move_tensor(self.wavelength, device, dtype),
            move_tensor(self.flux, device, dtype),
            None if self.error is None else move_tensor(self.error, device, dtype),
            fill=self.fill,
        )


def _convolve(y: Tensor, kernel: Tensor) -> Tensor:
    shape = y.shape
    flat = y.reshape(-1, 1, shape[-1])
    out = torch.nn.functional.conv1d(
        flat, kernel.flip(0).view(1, 1, -1), padding=kernel.numel() // 2
    )
    return out.reshape(shape)
