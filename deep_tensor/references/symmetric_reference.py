import abc
import math
from typing import Tuple

import torch
from torch import Tensor

from .reference import Reference
from ..domains import BoundedDomain, Domain
from ..tools import check_finite


class SymmetricReference(Reference, abc.ABC):
    
    def __init__(self, domain: Domain | None = None):
        if domain is None:
            domain = BoundedDomain([-4.0, 4.0])
        self._domain = domain
        self._is_truncated = isinstance(domain, BoundedDomain)
        self._set_cdf_bounds()
        return

    @abc.abstractmethod
    def _eval_unit_cdf(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns the values of the CDF and PDF of the unit reference
        distribution evaluated at each value of us.
        
        Parameters
        ----------
        us: 
            A vector or matrix of values at which to evaluate the 
            CDF and PDF of the unit reference distribution.
        
        Returns
        -------
        zs:
            A vector or matrix of the same dimension as us, containing 
            the CDF of the unit reference distribution evaluated at 
            each element of us.
        dzdus:
            A vector or matrix of the same dimension as us, containing 
            the PDF of the unit reference distribution evaluated at 
            each element of us.
        
        """
        pass
    
    @abc.abstractmethod
    def _eval_unit_pdf(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns the values of the PDF and gradient of the PDF of the 
        unit reference distribution evaluated at each value of us.
        
        Parameters
        ----------
        us: 
            A vector or matrix of values at which to evaluate the 
            PDF and gradient of the PDF of the unit reference 
            distribution.
        
        Returns
        -------
        ps:
            A vector or matrix of the same dimension as us, containing 
            the PDF of the unit reference distribution evaluated at 
            each element of us.
        dpdus:
            A vector or matrix of the same dimension as us, containing 
            the gradient of the PDF of the unit reference distribution 
            evaluated at each element of us.
        
        """
        pass

    @abc.abstractmethod
    def _invert_unit_cdf(self, zs: Tensor) -> Tensor:
        """Returns the inverse of the CDF of the unit reference 
        distribution evaluated at each element of zs.
        
        Parameters
        ----------
        zs:
            A matrix or vector containing values at which to evaluate the 
            inverse of the CDF of the unit reference distribution.

        Returns
        -------
        us:
            A matrix or vector of the same dimension as zs, containing 
            the inverse of the CDF of the unit reference distribution 
            evaluated at each element of zs.
        
        """
        pass
    
    @abc.abstractmethod
    def _eval_unit_potential(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns the negative log-PDF and gradient of the negative 
        log-PDF of the reference distribution evaluated at each element 
        of us.

        Parameters
        ----------
        us:
            An n * d matrix vector containing samples distributed 
            according to the joint reference distribution.

        Returns
        -------
        neglogps:
            An n-dimensional vector containing the potential of the 
            joint unit reference distribution evaluated at each sample 
            in us.
        grad_neglogps:
            An n * d matrix containing the gradient of the negative 
            logarithm of the joint unit reference density evaluated at 
            each sample in us.
        
        """
        pass

    @abc.abstractmethod
    def _eval_unit_potential_unnormalised(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns the negative log-PDF and gradient of the negative 
        log-PDF of the reference distribution evaluated at each element 
        of us.

        Parameters
        ----------
        us:
            An n * d matrix vector containing samples distributed 
            according to the joint reference distribution.

        Returns
        -------
        neglogps:
            An n-dimensional vector containing the potential of the 
            joint unit reference distribution evaluated at each sample 
            in us.
        grad_neglogps:
            An n * d matrix containing the gradient of the negative 
            logarithm of the joint unit reference density evaluated at 
            each sample in us.
        
        """
        pass
    
    def _set_cdf_bounds(self) -> None:
        """Sets the minimum and maximum possible values of the CDF 
        based on the bounds of the domain.
        """
        
        if self._is_truncated:
            # These are stored as Python floats, so are always computed 
            # in double precision (on the CPU)
            factory_kwargs = {"dtype": torch.float64, "device": "cpu"}
            left = torch.tensor(self._domain._left, **factory_kwargs)
            right = torch.tensor(self._domain._right, **factory_kwargs)
            self._cdf_left = self._eval_unit_cdf(left)[0].item()
            self._cdf_right = self._eval_unit_cdf(right)[0].item()
        else:
            self._cdf_left = 0.0
            self._cdf_right = 1.0

        # Normalising constant for PDF
        self._norm = self._cdf_right - self._cdf_left
        return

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
        rs = self._project_to_domain(rs)
        zs, dzdrs = self._eval_unit_cdf(rs)
        zs = (zs - self._cdf_left) / self._norm
        dzdrs = dzdrs / self._norm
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
        rs = self._project_to_domain(rs)
        ps, dpdrs = self._eval_unit_pdf(rs)
        ps = ps / self._norm
        dpdrs = dpdrs / self._norm
        return ps, dpdrs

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
        check_finite(zs)
        zs = self._cdf_left + zs * self._norm
        us = self._invert_unit_cdf(zs)
        return us
        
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
        rs = self._project_to_domain(rs)
        dim_rs = rs.shape[1]
        neglogprs, grad_neglogprs = self._eval_unit_potential(rs)
        # Normalise to account for the truncated sections of the reference
        neglogprs = neglogprs + dim_rs * math.log(self._norm)
        return neglogprs, grad_neglogprs
    
    def _eval_potential_unnormalised(self, rs: Tensor) -> Tuple[Tensor, Tensor]:
        rs = self._project_to_domain(rs)
        return self._eval_unit_potential_unnormalised(rs)