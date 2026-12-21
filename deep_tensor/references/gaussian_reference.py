import math
from typing import Tuple

import torch
from torch import Tensor

from .symmetric_reference import SymmetricReference
from ..tools import eps


class GaussianReference(SymmetricReference):
    r"""The standard $d$-dimensional Gaussian density, $\mathcal{N}(\boldsymbol{0}_{d}, \boldsymbol{I}_{d})$.

    The density must be truncated to a bounded interval.
    
    Parameters
    ----------
    domain:
        The domain on which the density is defined in each dimension. 
        The default is `BoundedDomain([-4.0, 4.0])`.
    
    """
    
    def _eval_unit_cdf(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        zs = 0.5 * (1.0 + torch.erf(us / (2.0 ** 0.5)))
        dzdus = torch.exp(-0.5 * us ** 2) / ((2.0 * torch.pi) ** 0.5)
        return zs, dzdus
    
    def _eval_unit_pdf(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        ps = torch.exp(-0.5 * us ** 2) / ((2.0 * torch.pi) ** 0.5)
        grad_ps = -us * ps
        return ps, grad_ps
    
    def _invert_unit_cdf(self, zs: Tensor) -> Tensor:
        zs = zs.clamp(eps(zs), 1.0-eps(zs))
        us = 2.0 ** 0.5 * torch.erfinv(2.0*zs-1.0)
        return us

    def _eval_unit_potential(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        dim_us = us.shape[1]
        neglogps = (0.5 * dim_us * math.log(2.0*torch.pi) 
                    + 0.5 * us.square().sum(dim=1))
        grad_neglogps = us.clone()  # gradient of negative log
        return neglogps, grad_neglogps
    
    def _eval_unit_potential_unnormalised(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        neglogps = 0.5 * us.square().sum(dim=1)
        grad_neglogps = us.clone()
        return neglogps, grad_neglogps