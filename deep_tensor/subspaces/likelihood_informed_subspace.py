from __future__ import annotations

import logging
import math
from typing import Callable, Tuple

import torch 
from torch import Tensor

from .subspace import Subspace
from ..debiasing.importance_sampling import estimate_ess_ratio
from ..references import GaussianReference
from ..tools.logs import TRANSIENT


logger = logging.getLogger("deep_tensor.lis")

UPDATE_METHODS_LIS = ("rebuild", "augment")


class LikelihoodInformedSubspace(Subspace):
    r"""Constructs a likelihood-informed subspace for each DIRT layer.

    As with a `FixedSubspace`, each layer of the DIRT is constructed by
    approximating a function of $r \ll d$ variables, and in the
    remaining $d - r$ directions the reference density is left
    unchanged. Unlike a `FixedSubspace`, however, the subspace is
    computed adaptively, using gradients of the target function, prior
    to the construction of each layer [@Cui2022b, @Zahm2022].

    Parameters
    ----------
    dim:
        The dimension, $d$, of the (full) target random variable.
    num_comp:
        The number of samples, $M$, of the complement coordinates used
        to evaluate the profile function (see the Notes of
        `FixedSubspace`). If `num_comp=0`, the complement coordinates
        are set to zero (the mean of the reference density), and each
        evaluation of the profile function needs a single evaluation of
        the target function. Otherwise, each evaluation needs $M$
        evaluations of the target function.
    fixed_comp:
        Whether to use the same $M$ complement samples every time the
        profile function is evaluated during the construction of a
        given layer (`True`), or to draw new samples at every
        evaluation (`False`). If `True`, a new set of samples is drawn
        each time the subspace is updated.
    update_method:
        How to update the subspace prior to the construction of each
        layer. This can be `'rebuild'` (compute a new subspace from
        scratch) or `'augment'` (retain the current subspace and add
        new directions from its orthogonal complement). If
        `update_method='augment'`, the dimension of the subspace never
        decreases from one layer to the next.
    num_samples_gram:
        The number of samples, $N$, used to construct an importance
        sampling estimate of the Gram matrix (see Notes). Each update
        of the subspace requires $N$ evaluations of the target function
        and its gradient.
    eps:
        The tolerance, $\epsilon$, used to select the dimension of the
        subspace (see Notes).
    initial_basis:
        A $d \times r_{0}$ matrix with orthonormal columns used to
        initialise the subspace. Note that this is only supported if
        `update_method='augment'`.

    Notes
    -----
    We use the notation introduced in the Notes of `FixedSubspace`.
    Given the $k$th ratio function, $\pi_{k}(\cdot)$, we define
    $$
        f_{k}(\cdot) := \pi_{k}(\cdot) / \rho(\cdot),
    $$
    which plays the role of a likelihood function relative to the
    reference density. To identify the directions in which
    $\pi_{k}(\cdot)$ differs most from $\rho(\cdot)$, we consider the
    Gram matrix
    $$
        H_{k} := \int_{\mathbb{R}^{d}}
            \nabla \log f_{k}(\theta) \, \nabla \log f_{k}(\theta)^{\top}
            \, \pi_{k}(\theta) \, \mathrm{d}\theta,
    $$
    where $\pi_{k}(\cdot)$ is taken to be normalised. The columns of 
    $V_{r}$ are defined as the $r$ dominant eigendirections of $H_{k}$.

    We estimate $H_{k}$ using self-normalised importance sampling, with
    the reference density as the biasing density:
    $$
        H_{k} \approx \sum_{j=1}^{N} w_{j} \,
            \nabla \log f_{k}(\theta^{(j)}) \,
            \nabla \log f_{k}(\theta^{(j)})^{\top},
        \qquad
        w_{j} := \frac{f_{k}(\theta^{(j)})}{\sum_{l=1}^{N} f_{k}(\theta^{(l)})},
        \,
        \{\theta^{(j)}\}_{j=1}^{N} \sim \rho(\cdot).
    $$
    Let $\lambda_{1} \geq \lambda_{2} \geq \cdots \geq \lambda_{d}
    \geq 0$ denote the eigenvalues of the estimate of $H_{k}$. The
    dimension of the subspace is chosen as the smallest $r$ such that
    $$
        \frac{1}{2}\left(\sum_{i=r+1}^{d}\lambda_{i}\right)^{1/2}
            \leq \epsilon.
    $$
    This criterion is motivated by the results of @Zahm2022, which
    bound the error of the resulting low-dimensional approximation in
    terms of the sum of the trailing eigenvalues of $H_{k}$.
    Irrespective of $\epsilon$, the subspace always has a dimension of
    at least $2$.

    If `update_method='rebuild'`, the columns of $V_{r}$ are the
    leading $r$ eigenvectors of the estimate of $H_{k}$. If
    `update_method='augment'`, the current basis is retained, and is
    augmented with the leading eigenvectors of
    $V_{\perp}V_{\perp}^{\top}H_{k}V_{\perp}V_{\perp}^{\top}$ (that is,
    the Gram matrix restricted to the current complement subspace). In
    this case, the criterion above is applied to the eigenvalues of
    the restricted Gram matrix.

    Note that a `LikelihoodInformedSubspace` requires the use of a
    Gaussian reference density and a target function that provides
    gradients (*i.e.,* a `TargetFunc` constructed with
    `grad_neglogfx`).

    """

    def __init__(
        self, 
        dim: int, 
        num_comp: int = 0,
        fixed_comp: bool = True,
        update_method: str = "augment",
        num_samples_gram: int = 100,
        eps: float = 0.01,
        initial_basis: Tensor | None = None
    ):
        
        if update_method not in UPDATE_METHODS_LIS:
            msg = (
                "Unknown update method. Accepted methods are `"
                f"{"`, `".join(UPDATE_METHODS_LIS)}`."
            )
            raise Exception(msg)

        self._num_comp = num_comp 
        self._fixed_comp = fixed_comp
        self._update_method = update_method
        self._num_samples_gram = num_samples_gram
        self._eps = eps
        self._num_eval = 0
        self._num_eval_grad = 0
        self._initial_basis = initial_basis
        if self._initial_basis is None:
            self._basis_red = torch.zeros((dim, 0))
            self._basis_comp = torch.eye(dim)
        else:
            self._basis_red = self._initial_basis.clone()
            self._basis_comp = self._compute_basis_comp(self._basis_red)
        if self._fixed_comp and self._num_comp > 0:
            self._compute_samples_comp(self._num_comp)
        self._P_red = self._basis_red @ self._basis_red.T
        self._P_comp = self._basis_comp @ self._basis_comp.T
        return
    
    @property
    def _is_fixed(self) -> bool:
        return False

    def _check_weights(self, weights: Tensor) -> Tensor:
        """Checks a set of importance weights."""
        if ~weights.isnan().any():
            return weights
        msg = "Some weights take NaN values."
        logger.warning(msg)
        return weights.nan_to_num()
    
    def _compute_dim(self, eigvals: Tensor) -> int:
        """Computes the dimension of the updated LIS based on the 
        eigenvalues of the Gram matrix.
        """
        energies = torch.cumsum(eigvals.abs(), dim=0)
        dim_comp = torch.sum(0.5 * torch.sqrt(energies) <= self._eps)
        dim_red = self._dim - dim_comp
        return int(dim_red)
    
    def _build_gram(self, grad_neglogliks: Tensor, weights: Tensor) -> Tensor:
        """Computes an importance sampling estimate of the Gram matrix."""
        grad_neglogliks = torch.nan_to_num(grad_neglogliks)
        H = (weights[:, None] * grad_neglogliks).T @ grad_neglogliks
        return H

    def _update_basis_augment(self, eigvals: Tensor, eigvecs: Tensor) -> None:
        """Augments the existing basis with a new set of (orthogonal) 
        vectors.
        """
        dim_aug = self._compute_dim(eigvals)
        if dim_aug < 2 - self._dim_red:
            msg = "Dimension of computed subspace is less than 2. Increasing..."
            logger.info(msg)
            dim_aug = 2 - self._dim_red
        basis_aug = eigvecs.flip(dims=(1,))[:, :dim_aug]
        self._basis_red = torch.hstack((self._basis_red, basis_aug))
        return 

    def _update_basis_rebuild(self, eigvals: Tensor, eigvecs: Tensor) -> None:
        """Computes a new basis from scratch."""
        dim_red = self._compute_dim(eigvals)
        if dim_red < 2:
            msg = "Dimension of computed subspace is less than 2. Increasing..."
            logger.info(msg)
            dim_red = 2
        self._basis_red = eigvecs.flip(dims=(1,))[:, :dim_red]
        return
    
    def _print_diagnostics(self, ess: Tensor) -> None:
        diagnostics = [
            f"Dim: {self._dim_red}", 
            f"ESS: {round(float(ess))}"
        ]
        logger.info(" | ".join(diagnostics))
        return
    
    def _update(
        self, 
        grad_neglogratio: Callable[[Tensor], Tuple[Tensor, Tensor, Tensor]],
        reference: GaussianReference
    ) -> None:

        if self._update_method not in UPDATE_METHODS_LIS:
            msg = (
                "Unknown update method provided. "
                + "Accepted values are " 
                + ", ".join(UPDATE_METHODS_LIS) + "."
            )
            raise Exception(msg)

        logger.info("Computing estimate of Gram matrix...", extra=TRANSIENT)

        rs = reference.random(self._num_samples_gram, self._dim, **self._factory_kwargs)
        neglogref_rs, neglogratios, grad_neglogratios = grad_neglogratio(rs)
        self._num_eval += self._num_samples_gram
        self._num_eval_grad += self._num_samples_gram

        log_weights = neglogref_rs - neglogratios
        log_weights -= log_weights.max()
        weights = log_weights.exp() / log_weights.exp().sum()
        weights = self._check_weights(weights)

        grad_neglogref_rs = reference.eval_potential(rs)[1]
        grad_neglogliks = grad_neglogratios - grad_neglogref_rs

        gram = self._build_gram(grad_neglogliks, weights)
        if self._update_method == "augment":
            gram = self._P_comp @ gram @ self._P_comp 
        eigvals, eigvecs = torch.linalg.eigh(gram)

        if self._update_method == "augment":
            self._update_basis_augment(eigvals, eigvecs)
        elif self._update_method == "rebuild":
            self._update_basis_rebuild(eigvals, eigvecs)
        self._basis_comp = self._compute_basis_comp(self._basis_red)    
        self._P_red = self._basis_red @ self._basis_red.T
        self._P_comp = self._basis_comp @ self._basis_comp.T
        
        if self._fixed_comp and self._num_comp > 0:
            self._compute_samples_comp(self._num_comp)

        if logger.isEnabledFor(logging.INFO):
            ess = estimate_ess_ratio(log_weights) * self._num_samples_gram
            self._print_diagnostics(ess)
        return 
    
    def _eval_neglogprofile(
        self, 
        eval_neglogratio: Callable[[Tensor], Tensor], 
        vs_red: Tensor
    ) -> Tensor:

        xs_red = self._eval_coef2red(vs_red)

        if self._num_comp == 0:
            return eval_neglogratio(xs_red)
        
        num_red = xs_red.shape[0]
        if self._fixed_comp:
            vs_comp = self._vs_comp.expand(num_red, -1, -1)
            xs_comp = self._xs_comp[None, :, :]
        else: 
            xs_comp = self._generate_xs_comp(self._num_comp * num_red)
            vs_comp = self._eval_comp2coef(xs_comp)
            xs_comp = xs_comp.reshape(num_red, self._num_comp, self._dim)
            vs_comp = vs_comp.reshape(num_red, self._num_comp, self._dim_comp)
        
        xs = xs_red[:, None, :] + xs_comp
        xs = xs.reshape(-1, self._dim_red + self._dim_comp)
        neglogratios = eval_neglogratio(xs)
        neglogratios = neglogratios.reshape(num_red, self._num_comp)

        # Remove component of complement density evaluated as part of ratio
        neglogrefs_comp = 0.5 * vs_comp.square().sum(dim=-1)

        neglogratios_mean = (
            - torch.logsumexp(neglogrefs_comp-neglogratios, dim=1)
            + math.log(self._num_comp)
        )
        return neglogratios_mean 

    def _clone(self) -> LikelihoodInformedSubspace:
        subspace = LikelihoodInformedSubspace(
            dim=self._dim, 
            num_comp=self._num_comp,
            fixed_comp=self._fixed_comp,
            update_method=self._update_method,
            num_samples_gram=self._num_samples_gram, 
            eps=self._eps, 
            initial_basis=self._basis_red
        )
        return subspace