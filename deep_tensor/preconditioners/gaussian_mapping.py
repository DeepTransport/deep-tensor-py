from typing import Tuple

import torch
from torch import Tensor
from torch import linalg

from .preconditioner import Preconditioner
from ..references import GaussianReference


class GaussianMapping(Preconditioner):
    r"""A mapping between two Gaussian densities.
    
    This preconditioner provides a mapping between the standard 
    Gaussian density and a Gaussian density with an arbitrary mean and 
    covariance.

    This preconditioner is lower triangular (or diagonal, if 
    `diag=True`).

    Parameters
    ----------
    mean:
        A $d$-dimensional vector representing the mean of the target 
        Gaussian density.
    cov:
        A $d \times d$ matrix representing the covariance of the target 
        Gaussian density.
    reference:
        The reference density. If this is not specified, it will be set 
        to the unit Gaussian density with support on $[-4, 4]^{d}$.
    diag:
        Whether `cov` is a diagonal matrix. If `diag=False`, the 
        mapping can only be applied to samples of the first $k$ 
        variables (`subset='first'`); if `diag=True`, it can also be 
        applied to samples of the last $k$ variables 
        (`subset='last'`).
    
    Notes
    -----
    This preconditioner must be used with a `GaussianReference`.

    """

    def __init__(
        self,
        mean: Tensor,
        cov: Tensor, 
        reference: GaussianReference | None = None,
        diag: bool = False
    ):
        if reference is None:
            reference = GaussianReference()
        elif not isinstance(reference, GaussianReference):
            msg = "Reference density must be Gaussian."
            raise Exception(msg)
        self._mean = mean.flatten()
        self._cov = cov 
        self._diag = diag
        self._L: Tensor = linalg.cholesky(cov)
        self._R: Tensor = linalg.inv(self._L)
        self.reference = reference
        self.dim = self._mean.flatten().numel()
        return

    def _check_subset(self, subset: str) -> None:
        if self._diag is False and subset == "last":
            msg = ("Preconditioner is only well-defined when "
                    "subset='first', unless diag=True.")
            raise Exception(msg)
        return

    def Q(self, us: Tensor, subset: str = "first") -> Tuple[Tensor, Tensor]:
        self._check_subset(subset)
        dim_us = us.shape[1]
        if subset == "first":
            xs = self._mean[:dim_us] + (us @ self._L[:dim_us, :dim_us].T)
            Ls = self._L.diag()[:dim_us]
        else:
            xs = self._mean[-dim_us:] + (us @ self._L[-dim_us:, -dim_us:].T)
            Ls = self._L.diag()[-dim_us:]
        neglogdet = -Ls.log().sum().item()
        neglogdets = us.new_full((us.shape[0],), neglogdet)
        return xs, neglogdets
    
    def Q_inv(self, xs: Tensor, subset: str = "first") -> Tuple[Tensor, Tensor]:
        self._check_subset(subset)
        dim_xs = xs.shape[1]
        if subset == "first":
            us = (xs - self._mean[:dim_xs]) @ self._R[:dim_xs, :dim_xs].T
            Rs = self._R.diag()[:dim_xs]
        else:
            us = (xs - self._mean[-dim_xs:]) @ self._R[-dim_xs:, -dim_xs:].T
            Rs = self._R.diag()[-dim_xs:]
        neglogdet = -Rs.log().sum().item()
        neglogdets = xs.new_full((xs.shape[0],), neglogdet)
        return us, neglogdets
    
    def jac_Q(self, us: Tensor, subset: str = "first") -> Tuple[Tensor, Tensor, Tensor]:
        self._check_subset(subset)
        num_us, dim_us = us.shape
        xs, neglogdets = self.Q(us, subset)
        if subset == "first":
            dxdus = self._L[:dim_us, None, :dim_us].repeat(1, num_us, 1)
        else:
            dxdus = self._L[-dim_us:, None, -dim_us:].repeat(1, num_us, 1)
        return xs, neglogdets, dxdus