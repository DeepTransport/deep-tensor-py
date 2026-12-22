from typing import Tuple

import torch
from torch import Tensor 

from .reference import Reference
from ..domains import BoundedDomain


class UniformReference(Reference):
    r"""The standard $d$-dimensional uniform density, $\mathcal{U}([0, 1]^{d})$.

    Notes
    -----
    A UniformReference cannot be used in combination with a reduced 
    subspace when constructing a DIRT approximation; instead, a 
    GaussianReference must be used.

    """

    def __init__(self):
        self._domain = BoundedDomain([0.0, 1.0])
        self._pdf = 1.0
        return
    
    def invert_cdf(self, zs: Tensor) -> Tensor:
        r"""Returns the values of the reference distribution 
        corresponding to a set of points on the CDF.
        
        Parameters
        ----------
        zs: 
            A matrix or vector containing values in $[0, 1]$.

        Returns
        -------
        rs:
            A matrix or vector of the same shape as `zs`, containing 
            the points from the reference density corresponding to each 
            element of `zs`.
        
        """
        return zs
    
    def eval_cdf(self, rs: Tensor) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the CDF and PDF (i.e., the gradient of the CDF) of 
        the reference distribution at a set of values.
        
        Parameters
        ----------
        rs:
            A matrix or vector containing samples from the reference 
            density.
            
        Returns
        -------
        zs:
            A matrix or vector of the same shape as `rs`, containing 
            the CDF of the reference density evaluated at each element 
            of `rs`.
        dzdrs:
            A matrix or vector of the same shape as `rs`, containing 
            the reference density evaluated at each element of `rs`.
        
        """
        self._check_samples_in_domain(rs)
        zs = rs.clone()
        dzdrs = torch.ones_like(rs)
        return zs, dzdrs 
    
    def eval_pdf(self, rs: Tensor) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the PDF and gradient of the PDF of the reference 
        distribution at a set of values.
        
        Parameters
        ----------
        rs:
            A matrix or vector containing samples from the reference 
            density.
            
        Returns
        -------
        pdfs:
            A matrix or vector of the same shape as `rs`, containing 
            the reference density evaluated at each element of `rs`.
        grad_pdfs:
            A matrix or vector of the same shape as `rs`, containing 
            the gradient of the reference density evaluated at each 
            element of `rs`.
        
        """
        self._check_samples_in_domain(rs)
        prs = torch.ones_like(rs)
        grad_prs = torch.zeros_like(rs)
        return prs, grad_prs
    
    def eval_potential(self, rs: Tensor) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the potential function (i.e., negative logarithm) 
        and the gradient of the potential function of the reference at 
        a set of points.

        Parameters
        ----------
        rs:
            An $n \times d$ matrix containing points at which to 
            evaluate the potential function and its gradient.

        Returns
        -------
        neglogrefs:
            An $n$-dimensional vector containing the potential function 
            evaluated at each sample in `rs`.
        grad_neglogrefs:
            An $n \times d$ matrix where each row contains the gradient 
            of the potential function evaluated at the corresponding 
            sample in `rs`.
        
        """
        self._check_samples_in_domain(rs)
        neglogprs = rs.new_zeros((rs.shape[0],))
        grad_neglogprs = torch.zeros_like(rs)
        return neglogprs, grad_neglogprs
    
    def _eval_potential_unnormalised(self, rs: Tensor) -> Tuple[Tensor, Tensor]:
        return self.eval_potential(rs)