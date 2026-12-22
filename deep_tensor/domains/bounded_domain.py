from typing import List

from torch import Tensor

from .linear_domain import LinearDomain


class BoundedDomain(LinearDomain):
    r"""Mapping from a bounded domain to $[-1, 1]$.
    
    This class provides a linear mapping from a bounded domain, 
    $[x_{0}, x_{1}]$, to $[-1, 1]$.
    
    Parameters
    ----------
    bounds:
        A list (or tensor) containing the lower and upper bounds of the 
        domain, $[x_{0}, x_{1}]$, where $x_{0} < x_{1}$. The default 
        choice is `[-1.0, 1.0]` (in which case the mapping is the 
        identity mapping).
    
    """

    def __init__(self, bounds: List | None = None):  
        if bounds is None:
            bounds = [-1.0, 1.0]
        if isinstance(bounds, Tensor):
            bounds = bounds.tolist()
        self._check_bounds(bounds)
        self._bounds = bounds
        self._mean = 0.5 * (bounds[0] + bounds[1])
        self._dxdl = 0.5 * (bounds[1] - bounds[0])
        return