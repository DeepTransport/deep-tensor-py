from typing import Tuple
import warnings

import torch
from torch import Tensor


def resolve_factory_kwargs(
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None
) -> Tuple[torch.device, torch.dtype]:
    """Resolves the device and dtype passed to a constructor.

    Arguments that are not specified are replaced with the current
    PyTorch defaults. The defaults are looked up when this function is
    called (rather than when the package is imported), so that
    `torch.set_default_dtype()`, `torch.set_default_device()` and the
    `torch.device` context manager behave as they would for any other
    PyTorch object.

    """
    device = default_device() if device is None else torch.device(device)
    dtype = torch.get_default_dtype() if dtype is None else dtype
    if not dtype.is_floating_point:
        msg = f"dtype must be a floating point type (got {dtype})."
        raise TypeError(msg)
    return device, dtype


def default_device() -> torch.device:
    """Returns the device that PyTorch allocates new tensors on by
    default (accounting for the `torch.device` context manager).
    """
    return torch.empty(0).device


def check_precision(dtype: torch.dtype) -> None:
    """Warns the user if a dtype with less than double precision is
    being used.
    """
    if torch.finfo(dtype).bits >= 64:
        return
    msg = (
        f"Using `{dtype}` rather than `torch.float64`. The algorithms "
        "in deep_tensor are designed for double precision, and may be "
        "inaccurate at lower precision. To use double precision, pass " 
        "`dtype=torch.float64` when constructing the basis, or call "
        "`torch.set_default_dtype(torch.float64)`."
    )
    warnings.warn(msg)
    return


def eps(x: Tensor | torch.dtype) -> float:
    """Returns the machine epsilon associated with the dtype of a 
    tensor (or a dtype).
    """
    dtype = x if isinstance(x, torch.dtype) else x.dtype
    return torch.finfo(dtype).eps
