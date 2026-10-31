import abc

import torch
from torch import Tensor

from .spectral import Spectral
from .spectral_cdf import SpectralCDF


class TrigoCDF(SpectralCDF, abc.ABC):

    def __init__(
        self, 
        error_tol: float, 
        device: torch.device, 
        dtype: torch.dtype
    ):
        SpectralCDF.__init__(self, error_tol, device=device, dtype=dtype)
        return
    
    def _grid_measure(self, n: int) -> Tensor:
        return torch.linspace(-torch.pi, 0.0, n, **self._factory_kwargs)
    
    def _eval_int_deriv(self, ps: Tensor, ls: Tensor) -> Tensor:
        thetas = Spectral._l2theta(ls)
        zs = SpectralCDF._eval_int_deriv(self, ps, -thetas)
        return zs
    
    def _eval_cdf(self, ps: Tensor, ls: Tensor) -> Tensor:
        thetas = Spectral._l2theta(ls)
        zs = SpectralCDF._eval_cdf(self, ps, -thetas)
        return zs 
    
    def _invert_cdf(self, ps: Tensor, zs: Tensor):
        ls = SpectralCDF._invert_cdf(self, ps, zs)
        return torch.cos(-ls)