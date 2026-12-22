from __future__ import annotations

import math
from typing import Callable, Tuple

import torch
from torch import Tensor

from .subspace import Subspace
from ..references import GaussianReference


class FixedSubspace(Subspace):
    r"""A fixed subspace within which to construct each layer of the DIRT.

    Each layer of the DIRT is constructed by approximating a function 
    of $r \ll d$ variables. In the remaining $d - r$ directions the 
    reference density is left unchanged.

    Parameters
    ----------
    basis:
        A $d \times r$ matrix, $V_{r}$, with orthonormal 
        columns that span the subspace (in the reference domain). 
    num_comp:
        The number of samples, $M$, of the complement coordinates used 
        to evaluate the profile function (see Notes). If `num_comp=0`, 
        the complement coordinates are set to zero (the mean of the 
        reference density), and each evaluation of the profile 
        function needs a single evaluation of the target function. 
        Otherwise, each evaluation needs $M$ evaluations of the target 
        function.
    fixed_comp:
        Whether to use the same $M$ complement samples every time the 
        profile function is evaluated (`True`), or to draw new samples 
        at every evaluation (`False`). Fixing the samples makes the 
        profile function deterministic, which is generally preferable 
        when constructing tensor-train approximations.
    xs_comp:
        An $M \times d$ matrix of samples lying in the orthogonal 
        complement of the subspace, used in place of randomly generated 
        samples. Only used if `fixed_comp=True`. The number of rows 
        should equal `num_comp`.

    Notes
    -----
    Let $V_{\perp} \in \mathbb{R}^{d \times (d-r)}$ denote an 
    orthonormal basis for the orthogonal complement of the column space 
    of $V_{r}$ (computed internally). Any point in the reference domain 
    can then be written as
    $$
        \theta = V_{r}\theta_{r} + V_{\perp}\theta_{\perp}, 
        \qquad 
        \theta_{r} := V_{r}^{\top}\theta \in \mathbb{R}^{r}, \,
        \theta_{\perp} := V_{\perp}^{\top}\theta \in \mathbb{R}^{d-r}.
    $$

    To construct the $k$th layer of the DIRT, we build a SIRT to 
    approximate a low-dimensional version of the $k$th ratio function 
    $\pi_{k}(\cdot)$. To derive the low-dimensional version of 
    $\pi_{k}(\cdot)$, we start by defining 
    $$
        f_{k}(\cdot) := \pi_{k}(\cdot) / \rho(\cdot),
    $$
    where $\rho(\cdot)$ denotes the standard Gaussian density in $d$ 
    dimensions. Then, we define a low-dimensional approximation to 
    $f_{k}(\cdot)$ as the marginalisation of $f_{k}(\cdot)$ over the 
    $\theta_{\perp}$ component of the parameters:
    $$
        f_{k,r}(\theta_{r}) := 
        \int_{\mathbb{R}^{d-r}} f_{k}(V_{r}\theta_{r} + V_{\perp}\theta_{\perp}) 
            \rho_{\perp}(\theta_{\perp}) \, \mathrm{d}\theta_{\perp}.
    $$
    We can approximate $f_{k,r}(\cdot)$ using a Monte Carlo sum, as
    $$ 
        f_{k,r}(\theta_{r}) \approx 
        f_{k,r}^{M}(\theta_{r}) := 
        \frac{1}{M}\sum_{i=1}^{M} f_{k}(V_{r}\theta_{r} + V_{\perp}\theta_{\perp}^{(i)}), \qquad
            \{\theta_{\perp}^{(i)}\}_{i=1}^{M} \sim \rho_{\perp}(\cdot),
    $$
    where $\rho_{\perp}(\cdot)$ denotes the standard Gaussian density 
    in $d-r$ dimensions. We refer to $f_{k,r}^{M}(\cdot)$ as the 
    *profile function*. If $M = 0$, the complement coordinates are set 
    to zero, and the profile function is instead given by 
    $f_{k,r}^{M}(\theta_{r}) := f_{k}(V_{r}\theta_{r})$. The 
    low-dimensional version of $\pi_{k}(\cdot)$, 
    denoted by $\tilde{\pi}_{k}(\cdot)$, takes the form
    $$
        \tilde{\pi}_{k}(\theta) := 
        f_{k,r}^{M}(\theta_{r})\rho_{r}(\theta_{r})\rho_{\perp}(\theta_{\perp}),
    $$
    where $\rho_{r}(\cdot)$ denotes the standard Gaussian density in 
    $r$ dimensions. Observe that we need only approximate the component 
    of the approximation that depends on $\theta_{r}$; the component 
    depending on $\theta_{\perp}$ is just the standard Gaussian and 
    therefore available analytically.

    Note that a `FixedSubspace` requires the use of a Gaussian 
    reference density.

    """

    def __init__(
        self, 
        basis: Tensor,
        num_comp: int = 0,
        fixed_comp: bool = True,
        xs_comp: Tensor | None = None
    ):
        self._basis_red = basis
        self._basis_comp = self._compute_basis_comp(self._basis_red)
        self._num_comp = num_comp
        self._fixed_comp = fixed_comp
        self._num_eval = 0
        self._num_eval_grad = 0
        self._xs_comp = None
        if self._fixed_comp:
            if xs_comp is not None: 
                self._vs_comp = self._eval_comp2coef(xs_comp)
                self._xs_comp = xs_comp
            elif self._num_comp > 0:
                self._compute_samples_comp(self._num_comp)
        return
    
    @property
    def _is_fixed(self) -> bool:
        return True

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
            xs_comp = self._xs_comp[None, :, :]  # type: ignore
        else: 
            xs_comp = self._generate_xs_comp(self._num_comp * num_red)
            vs_comp = self._eval_comp2coef(xs_comp)
            xs_comp = xs_comp.reshape(num_red, self._num_comp, self._dim)
            vs_comp = vs_comp.reshape(num_red, self._num_comp, self._dim_comp)
        
        xs = xs_red[:, None, :] + xs_comp
        xs = xs.reshape(-1, self._dim)
        neglogratios = eval_neglogratio(xs)
        neglogratios = neglogratios.reshape(num_red, self._num_comp)

        # Remove component of complement density evaluated as part of ratio
        neglogrefs_comp = 0.5 * vs_comp.square().sum(dim=-1)

        neglogratios_mean = (
            - torch.logsumexp(neglogrefs_comp-neglogratios, dim=1)
            + math.log(self._num_comp)
        )
        return neglogratios_mean 
    
    def _update(
        self, 
        grad_neglogratio: Callable[[Tensor], Tuple[Tensor, Tensor, Tensor]],
        reference: GaussianReference
    ) -> None:
        return
    
    def _clone(self) -> FixedSubspace:
        subspace = FixedSubspace(
            basis=self._basis_red, 
            num_comp=self._num_comp, 
            fixed_comp=self._fixed_comp,
            xs_comp=self._xs_comp
        )
        return subspace
