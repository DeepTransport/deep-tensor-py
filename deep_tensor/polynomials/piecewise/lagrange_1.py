import torch
from torch import Tensor

from .piecewise import Piecewise


# Integrals of adjacent basis functions mapped to [0, 1]
LOCAL_MASS = [[2.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 6.0]]


class Lagrange1(Piecewise):
    r"""Piecewise linear polynomials.
    
    Parameters
    ----------
    num_elems:
        The number of elements to use.
    device:
        The device on which to store the basis. If not specified, the 
        current PyTorch default device is used.
    dtype:
        The floating point type of the basis. If not specified, the 
        current PyTorch default dtype is used.

    Notes
    -----
    To construct a piecewise linear basis, we divide the approximation 
    interval into `num_elems` equally sized elements. Then, within each 
    element a given function can be represented by
    $$
        f(x) \approx f(x_{0}) 
            + \frac{f(x_{1}) - f(x_{0})}{x_{1} - x_{0}}(x - x_{0}),
    $$
    where $x_{0}$ and $x_{1}$ denote the endpoints of the element.

    We use piecewise cubic polynomials to represent the (conditional) 
    CDFs corresponding to the piecewise linear representation of (the 
    square root of) the target density function.
    
    """

    def __init__(
        self, 
        num_elems: int, 
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None
    ):
        
        order = 1
        Piecewise.__init__(self, order, num_elems, device=device, dtype=dtype)
        self._nodes = self._grid.clone()
        
        jac = self._elem_size / self._domain_size
        local_mass = torch.tensor(LOCAL_MASS, **self._factory_kwargs)
        mass = self._build_mass_matrix(self._num_elems, jac, local_mass)
        self._mass_R = torch.linalg.cholesky(mass).T

        return
    
    def _build_mass_matrix(
        self,
        num_elems: int, 
        jac: Tensor, 
        local_mass: Tensor
    ) -> Tensor:
        """Constructs the mass matrix for a piecewise linear basis."""
        M = torch.zeros((num_elems+1, num_elems+1), **self._factory_kwargs)
        for i in range(num_elems):
            inds = torch.tensor([i, i+1], device=self._device)
            M[inds[:, None], inds[None, :]] += local_mass * jac
        return M

    def _eval_basis(self, ls: Tensor) -> Tensor:
        
        self._check_in_domain(ls)
        
        inds = torch.arange(ls.numel(), device=ls.device)
        left_inds = self._get_left_hand_inds(ls)
        # Map to local (element) coordinates
        ls_local = (ls-self._grid[left_inds]) / self._elem_size

        ii = torch.hstack((inds, inds))
        jj = torch.hstack((left_inds, left_inds+1))
        vals = torch.hstack((1.0-ls_local, ls_local))
        ps_shape = (ls.numel(), self._cardinality)
        ps = ls.new_zeros(ps_shape)
        ps[ii, jj] = vals
        
        return ps
    
    def _eval_basis_deriv(self, ls: Tensor) -> Tensor:

        self._check_in_domain(ls)
        
        inds = torch.arange(ls.numel(), device=ls.device)
        left_inds = self._get_left_hand_inds(ls)

        ii = torch.hstack((inds, inds))
        jj = torch.hstack((left_inds, left_inds+1))
        derivs = torch.ones_like(ls) / self._elem_size
        vals = torch.hstack((-derivs, derivs))

        dpdls_shape = (ls.numel(), self._cardinality)
        dpdls = ls.new_zeros(dpdls_shape)
        dpdls[ii, jj] = vals
        
        return dpdls