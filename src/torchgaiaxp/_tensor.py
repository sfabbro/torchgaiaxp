"""Tensor device, precision and storage helpers."""

import platform
from functools import cache

import numpy as np
import torch


@cache
def _mps_runtime_error() -> str | None:
    macos = platform.mac_ver()[0]
    torch_version = tuple(map(int, torch.__version__.split(".")[:2]))
    if macos and int(macos.split(".")[0]) < 15 and torch_version >= (2, 15):
        return (
            "PyTorch 2.15 and later require macOS 15 or later for MPS. "
            "Use a compatible PyTorch release (for example 2.14.1) or use device='cpu'."
        )
    return None


def check_mps_device(device) -> None:
    if device is not None and torch.device(device).type == "mps":
        error = _mps_runtime_error()
        if error is not None:
            raise RuntimeError(error)


def resolve_dtype(device, dtype, *, default=torch.float64) -> torch.dtype:
    """Keep the requested precision or choose a supported device default."""
    if device is not None and torch.device(device).type == "mps":
        check_mps_device(device)
        if dtype in (torch.float64, torch.complex128):
            raise ValueError(f"MPS does not support {dtype}. Use float32 or complex64, or use CPU.")
        if dtype is None:
            default = {torch.float64: torch.float32, torch.complex128: torch.complex64}.get(
                default, default
            )
    return default if dtype is None else dtype


def move_tensor(value: torch.Tensor, device=None, dtype=None) -> torch.Tensor:
    """Move and cast a tensor, taking the supported order for MPS transfers."""
    target = value.device if device is None else torch.device(device)
    if target.type == "mps":
        dtype = resolve_dtype(target, dtype, default=value.dtype)
    if (
        value.device.type == "mps"
        and dtype in (torch.float64, torch.complex128)
        and target.type != "mps"
    ):
        return value.to(device=target).to(dtype=dtype)
    return value.to(device=target, dtype=dtype)


def as_tensor(value, *, device=None, dtype=None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return move_tensor(value, device, dtype)
    if device is not None and torch.device(device).type == "mps":
        return move_tensor(torch.as_tensor(value), device, dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def from_host(value, *, device, dtype: torch.dtype, copy: bool = True) -> torch.Tensor:
    """Copy host data, or reuse writable storage when ``copy=False`` permits it."""
    dtype = resolve_dtype(device, dtype)
    array = np.asarray(value)
    if array.flags.writeable and array.dtype.isnative and all(stride >= 0 for stride in array.strides):
        # Let PyTorch copy to the destination dtype/device in one step.
        return torch.from_numpy(array).to(device=device, dtype=dtype, copy=copy)

    # PyTorch requires writable, native-endian buffers with nonnegative strides.
    owned = np.array(array, dtype=array.dtype.newbyteorder("="), copy=True)
    return torch.from_numpy(owned).to(device=device, dtype=dtype)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.device.type == "mps":
        check_mps_device(a.device)
        # MPS matmul can fail on strided or offset views.
        a = a.clone(memory_format=torch.contiguous_format) if a.storage_offset() else a.contiguous()
        b = b.clone(memory_format=torch.contiguous_format) if b.storage_offset() else b.contiguous()
    return a @ b
