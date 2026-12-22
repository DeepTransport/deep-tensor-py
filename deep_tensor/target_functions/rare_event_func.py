from typing import Callable, Tuple

import torch
from torch import Tensor

from .target_func import TargetFunc


class RareEventFunc(TargetFunc):
    r"""A function for rare event estimation problems.
    
    Parameters
    ----------
    func:
        A function which returns the negative logarithm of a (possibly 
        unnormalised version of) the target density function, and the 
        response function. If `vectorised=True`, the function should 
        accept an $n \times d$ matrix (where $n$ denotes the number of 
        samples and $d$ denotes the dimension of the parameters), and 
        return an $n$-dimensional vector containing the negative 
        log-density function evaluated at each sample, and an 
        $n$-dimensional vector containing the response function 
        evaluated at each sample. If `vectorised=False`, the function 
        should accept a $d$-dimensional vector and return two scalar 
        values.
    threshold: 
        The threshold, $z$, which defines a rare event.
    grad_func:
        A function which returns the negative logarithm of a (possibly 
        unnormalised version of) the target density function, the 
        gradient of the negative logarithm of the target density 
        function, the response function, and the gradient of the 
        response function with respect to the parameters. If 
        `vectorised=True`, the function should accept an $n \times d$ 
        matrix and return an $n$-dimensional vector, an $n \times d$ 
        matrix, an $n$-dimensional vector and an $n \times d$ matrix 
        (where each row of each matrix contains the corresponding 
        gradient evaluated at the corresponding sample). If 
        `vectorised=False`, the function should accept a 
        $d$-dimensional vector and return a scalar, a $d$-dimensional 
        vector, a scalar and a $d$-dimensional vector.
    vectorised:
        Whether `func` and `grad_func` accept multiple sets of 
        parameters.

    Notes
    -----
    This target function is used for problems in which we have a set of 
    parameters, $\theta \in \mathbb{R}^{d}$, with density $\pi(\cdot)$, 
    and want to estimate the probability that some response function 
    $F : \mathbb{R}^{d} \rightarrow \mathbb{R}$ is greater than or 
    equal to a threshold, $z$; that is,
    $$
        \mathbb{E}_{\pi}[\mathbb{I}_{\mathcal{F}}(\theta)], 
    $$
    where $\mathbb{I}_{\mathcal{F}}$ denotes the indicator function of 
    the set $\mathcal{F}$, which is defined as 
    $$
        \mathcal{F} := \{\theta : F(\theta) \geq z\}.
    $$
    When evaluated directly, the object returns the potential function 
    associated with the (unnormalised) optimal biasing density, 
    $\pi(\theta)\mathbb{I}_{\mathcal{F}}(\theta)$; that is, the 
    negative logarithm of $\pi(\theta)$ if $F(\theta) \geq z$, and 
    $\infty$ otherwise. In practice, this density is typically 
    approximated using a sequence of smoothed bridging densities 
    (see `SigmoidSmoothing` and `GaussianSmoothing`).
        
    """

    def __init__(
        self, 
        func: Callable[[Tensor], Tuple[Tensor, Tensor]],
        threshold: float,
        grad_func: Callable[[Tensor], Tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
        vectorised: bool = True
    ):
        self._user_func = func
        self._user_grad_func = grad_func
        self._threshold = threshold
        self._is_vectorised = vectorised
        self._has_grad = self._user_grad_func is not None
        return
    
    def __call__(self, xs: Tensor) -> Tensor:
        """Returns the negative logarithm of the product of (a quantity 
        proportional to) the density of the parameters and the rare 
        event indicator function.
        """
        neglogfxs, responses = self._func(xs)
        rare_event_indicator = responses >= self._threshold
        neglogfxs[~rare_event_indicator] = torch.inf
        return neglogfxs
    
    def _func_vectorised(self, xs: Tensor) -> Tuple[Tensor, Tensor]:
        if self._is_vectorised:
            return self._user_func(xs)
        num_xs = xs.shape[0]
        neglogfxs = xs.new_zeros(num_xs)
        responses = xs.new_zeros(num_xs)
        for i, x in enumerate(xs):
            neglogfxs[i], responses[i] = self._user_func(x)
        return neglogfxs, responses
    
    def _grad_func_vectorised(
        self, 
        xs: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        
        if self._user_grad_func is None:
            msg = "No gradients of the biasing density have been provided."
            raise Exception(msg)

        if self._is_vectorised:
            return self._user_grad_func(xs)
        
        num_xs = xs.shape[0]
        neglogfxs = xs.new_zeros(num_xs)
        grad_neglogfxs = torch.zeros_like(xs)
        responses = xs.new_zeros(num_xs)
        grad_responses = torch.zeros_like(xs)
        
        for i, x in enumerate(xs):
            neglogfxs[i], grad_neglogfxs[i], responses[i], grad_responses[i] = self._user_grad_func(x)
        
        return neglogfxs, grad_neglogfxs, responses, grad_responses
    
    def _func(self, xs: Tensor) -> Tuple[Tensor, Tensor]:
        neglogfxs, responses = self._func_vectorised(xs)
        self._check_neglogfxs(neglogfxs)
        return neglogfxs, responses
    
    def _grad_func(
        self, 
        xs: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        neglogfxs, grad_neglogfxs, responses, grad_responses = self._grad_func_vectorised(xs)
        self._check_neglogfxs(neglogfxs)
        return neglogfxs, grad_neglogfxs, responses, grad_responses