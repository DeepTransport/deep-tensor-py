import math

import torch
from torch import Tensor

from .recurr import Recurr
from ...tools import resolve_factory_kwargs


class Legendre(Recurr):
    r"""Legendre polynomials.
    
    Parameters
    ----------
    order:
        The maximum order of the polynomials, $n$.
    device:
        The device on which to store the basis. If not specified, the 
        current PyTorch default device is used.
    dtype:
        The floating point type of the basis. If not specified, the 
        current PyTorch default dtype is used.

    Notes
    -----
    The Legendre polynomials, defined on $(-1, 1)$, are given by the 
    recurrence relation [@Boyd2001]
    $$
        (k+1)\hat{p}_{k+1}(x) = (2k+1)x\hat{p}_{k}(x) - k\hat{p}_{k-1}(x), 
            \qquad k = 1, 2, \dots, n-1,
    $$ 
    where $n$ denotes the maximum order of the polynomials, 
    $\hat{p}_{0}(x) = 1$ and $\hat{p}_{1}(x) = x$. The corresponding 
    normalised polynomials are given by
    $$
        p_{k}(x) := \sqrt{2k+1}\hat{p}_{k}(x), 
            \qquad k = 0, 1, \dots, n.
    $$

    The polynomials are orthonormal with respect to the (normalised) 
    weighting function given by
    $$
        \lambda(x) = \frac{1}{2}.
    $$

    We use Chebyshev polynomials of the second kind to represent the 
    (conditional) CDFs corresponding to the Legendre representation of 
    (the square root of) the target density function.
        
    """

    def __init__(
        self, 
        order: int, 
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None
    ):
        self._device, self._dtype = resolve_factory_kwargs(device, dtype)
        n = torch.arange(order+1, **self._factory_kwargs)
        a = (2*n + 1) / (n + 1)
        b = torch.zeros_like(n)
        c = n / (n + 1)
        norm = torch.sqrt(2*n + 1)
        Recurr.__init__(self, order, a, b, c, norm)
        return

    @property
    def _domain(self) -> Tensor:
        return torch.tensor([-1.0, 1.0], **self._factory_kwargs)
    
    @property
    def _constant_weight(self) -> bool:
        return True
    
    def _sample_measure(self, n: int) -> Tensor:
        return 2.0 * torch.rand(n, **self._factory_kwargs) - 1.0

    def _eval_measure(self, ls: Tensor) -> Tensor:
        return torch.full_like(ls, 0.5)
    
    def _eval_measure_deriv(self, ls: Tensor) -> Tensor:
        return torch.zeros_like(ls)

    def _eval_log_measure(self, ls: Tensor) -> Tensor:
        return torch.full_like(ls, math.log(0.5))
        
    def _eval_log_measure_deriv(self, ls: Tensor) -> Tensor:
        return torch.zeros_like(ls)