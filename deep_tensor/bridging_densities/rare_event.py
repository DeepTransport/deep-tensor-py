import abc
import math
from types import NoneType
from typing import Dict, List, Sequence, Tuple

import torch 
from torch import Tensor

from .bridge import Bridge
from ..debiasing.importance_sampling import estimate_ess_ratio
from ..preconditioners import Preconditioner
from ..target_functions import RareEventFunc
from ..tools import estimate_dhell


class SmoothedIndicator(Bridge, abc.ABC):
    
    def __init__(
        self, 
        gammas: Sequence | Tensor | float, 
        betas: Sequence | Tensor | float = 1.0
    ):
        self._gammas, self._betas = self._parse_bridging_params(gammas, betas)
        self._num_layers = 0
        self._initialised = False
        self._is_adaptive = False
        self._eval_neglogratio_funcs = {
            "aratio": self._eval_neglogweights_aratio,
            "eratio": self._eval_neglogweights_eratio
        }
        self._grad_neglogweight_funcs = {
            "aratio": self._grad_neglogweights_aratio,
            "eratio": self._grad_neglogweights_eratio
        }
        return
    
    @property
    def _is_last(self) -> bool:
        return self._num_layers == (len(self._betas) - 1)

    @staticmethod
    def _parse_bridging_params(
        gammas, 
        betas
    ) -> Tuple[Dict[int, float], Dict[int, float]]:

        if isinstance(gammas, Tensor):
            gammas = gammas.tolist()
        if isinstance(betas, Tensor):
            betas = betas.tolist()
        
        if isinstance(gammas, float):
            gammas = [gammas]
        if isinstance(betas, float):
            betas = [betas]

        if abs(betas[-1] - 1.0) > 1e-6:
            raise Exception("Final beta value must be equal to 1.")

        if len(gammas) == 1:
            gammas *= len(betas)
        if len(betas) == 1:
            betas *= len(gammas)

        betas = {k: beta for k, beta in enumerate(betas)}
        gammas = {k: gamma for k, gamma in enumerate(gammas)}
        betas[-1] = 0.0
        gammas[-1] = 0.0
        
        return gammas, betas
    
    @abc.abstractmethod
    def _neglogsmoothind(self, gamma: float, Fs: Tensor) -> Tensor:
        """Evaluates the negative logarithm of the smooth surrogate to 
        the indicator function for a given value of the gamma parameter 
        and a set of response values.
        
        Parameters
        ----------
        gamma:
            The value of the shape parameter, gamma.
        Fs:
            An n-dimensional vector containing the value of the 
            response function at each of the set of samples.
        
        Returns
        -------
        negloginds:
            An n-dimensional vector containing the negative logarithm 
            of the smooth surrogate to the indicator function evaluated 
            at each element in the response vector.

        """
        pass

    @abc.abstractmethod
    def _grad_neglogsmoothind(
        self, 
        gamma: float, 
        Fs: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """TODO: write docstring for me..."""
        pass

    def _reset(self) -> None:
        self._num_layers = 0
        return

    def _initialise(
        self, 
        preconditioner: Preconditioner, 
        target_func: RareEventFunc
    ) -> None:
        
        if not isinstance(target_func, RareEventFunc):
            msg = "Target function must be of type 'RareEventFunc'."
            raise Exception(msg)

        Bridge._initialise(self, preconditioner, target_func)
        self._initialised = True
        return
    
    def _eval_pullback_split(self, us: Tensor) -> Tuple[Tensor, Tensor]:
        """Evaluates the pullback of the target density under the 
        preconditioning mapping.
        """
        xs, neglogdets = self._preconditioner.Q(us)
        neglogfxs, Fs = self._target_func._func(xs)
        neglogfus = neglogfxs + neglogdets
        return neglogfus, Fs
    
    def _grad_pullback_split(
        self, 
        us: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        
        self._check_grad()
        self._target_func: RareEventFunc

        xs, neglogdets, dxdus = self._preconditioner.jac_Q(us)
        neglogfxs, grad_neglogfxs, Fs, dFdxs = self._target_func._grad_func(xs)
        neglogfus = neglogfxs + neglogdets
        
        grad_neglogfus = self._grad_chain(grad_neglogfxs, dxdus)
        dFdus = self._grad_chain(dFdxs, dxdus)

        return neglogfus, grad_neglogfus, Fs, dFdus

    def _eval_neglogweights_aratio(
        self,
        neglogref_us: Tensor, 
        neglogfus: Tensor, 
        Fs: Tensor,
        neglogfus_dirt: Tensor
    ) -> Tensor:
        """Computes the negative logarithm of the ratio between the 
        current bridging density and the previous bridging density for 
        each sample.
        """
        
        k = self._num_layers
        negloginds = self._neglogsmoothind(self._gammas[k], Fs)
        negloginds_p = self._neglogsmoothind(self._gammas[k-1], Fs)
        negloginds_p[negloginds_p.isinf()] = 0.0
        
        neglogweights = (
            + (self._betas[k-1] - self._betas[k]) * neglogref_us 
            + (self._betas[k] - self._betas[k-1]) * neglogfus 
            + (negloginds - negloginds_p)
        )
        return neglogweights
    
    def _grad_neglogweights_aratio(
        self,
        neglogref_us: Tensor,
        grad_neglogref_us: Tensor,
        neglogfus: Tensor, 
        grad_neglogfus: Tensor,
        Fs: Tensor, 
        dFdus: Tensor,
        neglogfus_dirt: Tensor,
        grad_neglogfus_dirt: Tensor | None
    ) -> Tuple[Tensor, Tensor]:
        
        k = self._num_layers
        neglogweights = self._eval_neglogweights_aratio(
            neglogref_us, 
            neglogfus, 
            Fs, 
            neglogfus_dirt
        )

        # Compute gradient of indicator function w.r.t. u
        grad_negloginds = self._grad_neglogsmoothind(self._gammas[k], Fs)[1]
        grad_negloginds_p = self._grad_neglogsmoothind(self._gammas[k-1], Fs)[1]
        grad_negloginds = grad_negloginds[:, None] * dFdus
        grad_negloginds_p = grad_negloginds_p[:, None] * dFdus

        grad_neglogweights = (
            + (self._betas[k-1] - self._betas[k]) * grad_neglogref_us 
            + (self._betas[k] - self._betas[k-1]) * grad_neglogfus 
            + (grad_negloginds - grad_negloginds_p)
        )
        return neglogweights, grad_neglogweights
    
    def _eval_neglogweights_eratio(
        self,
        neglogref_us, 
        neglogfus, 
        Fs,
        neglogfus_dirt
    ) -> Tensor:
        """Computes the negative logarithm of the ratio between the 
        current bridging density and the DIRT approximation to the 
        previous bridging density for each particle.
        """
        k = self._num_layers
        negloginds = self._neglogsmoothind(self._gammas[k], Fs)
        neglogweights = (
            + (1.0 - self._betas[k]) * neglogref_us 
            + self._betas[k] * neglogfus
            + negloginds
            - neglogfus_dirt
        )
        return neglogweights

    def _grad_neglogweights_eratio(
        self,
        neglogref_us: Tensor,
        grad_neglogref_us: Tensor,
        neglogfus: Tensor, 
        grad_neglogfus: Tensor,
        Fs: Tensor, 
        dFdus: Tensor,
        neglogfus_dirt: Tensor,
        grad_neglogfus_dirt: Tensor
    ) -> Tuple[Tensor, Tensor]:
        
        neglogweights = self._eval_neglogweights_eratio(
            neglogref_us,
            neglogfus,
            Fs,
            neglogfus_dirt
        )

        k = self._num_layers
        grad_negloginds = self._grad_neglogsmoothind(self._gammas[k], Fs)[1]
        grad_negloginds = grad_negloginds[:, None] * dFdus
        
        grad_neglogweights = (
            + (1.0 - self._betas[k]) * grad_neglogref_us 
            + self._betas[k] * grad_neglogfus
            + grad_negloginds
            - grad_neglogfus_dirt
        )
        return neglogweights, grad_neglogweights
    
    def _eval_neglogratio(
        self,
        method: str,
        rs: Tensor,
        us: Tensor,
        neglogfus_dirt: Tensor
    ) -> Tensor:
        
        if not self._initialised:
            raise Exception("Need to call self.initialise().")
        
        neglogref_rs = self._reference._eval_potential_unnormalised(rs)[0]
        neglogref_us = self._reference._eval_potential_unnormalised(us)[0]
        neglogfus, Fs = self._eval_pullback_split(us)

        neglogratios = self._eval_neglogratio_funcs[method](
            neglogref_us,
            neglogfus, 
            Fs, 
            neglogfus_dirt
        ) + neglogref_rs
        return neglogratios
    
    def _grad_neglogratio(
        self,
        method: str,
        rs: Tensor,
        us: Tensor,
        neglogfus_dirt: Tensor,
        grad_neglogfus_dirt: Tensor | None, 
        dudrs: Tensor
    ) -> Tuple[Tensor, Tensor]:
        
        if grad_neglogfus_dirt is None and method == "eratio":
            msg = (
                "If method==`eratio`, the gradient of the DIRT density " 
                "must be passed in."
            )
            raise Exception(msg)
        
        # TODO: the naming for eval_potential could be split into 
        # a function of the same name and grad_potential... it probably
        # doesn't matter that much though

        neglogref_rs, grad_neglogref_rs = self._reference._eval_potential_unnormalised(rs)
        neglogref_us, grad_neglogref_us = self._reference._eval_potential_unnormalised(us)

        neglogfus, grad_neglogfus, Fs, dFdus = self._grad_pullback_split(us)

        neglogweights, grad_neglogweights = self._grad_neglogweight_funcs[method](
            neglogref_us,
            grad_neglogref_us,
            neglogfus, 
            grad_neglogfus,
            Fs, 
            dFdus,
            neglogfus_dirt,
            grad_neglogfus_dirt
        )
        # Convert gradient of log-weights w.r.t. u to gradient w.r.t. r
        grad_neglogweights = self._grad_chain(grad_neglogweights, dudrs)

        neglogratios = neglogweights + neglogref_rs
        grad_neglogratios = grad_neglogweights + grad_neglogref_rs
        return neglogratios, grad_neglogratios
    
    def _eval_neglogbridge(
        self, 
        neglogref_us: Tensor,
        neglogfus: Tensor,
        Fs: Tensor,
        num_layers: int | None = None  # in case we want to evaluate a previous density
    ) -> Tensor:
        k = num_layers if num_layers is not None else self._num_layers
        neglogsigmoids = self._neglogsmoothind(self._gammas[k], Fs)
        neglogbridges = (
            + (1.0 - self._betas[k]) * neglogref_us 
            + self._betas[k] * neglogfus 
            + neglogsigmoids
        )
        return neglogbridges

    def _grad_neglogbridge(
        self, 
        us: Tensor, 
        dudrs: Tensor 
    ) -> Tuple[Tensor, Tensor]:

        neglogref_us, grad_neglogref_us = self._reference._eval_potential_unnormalised(us)
        neglogfus, grad_neglogfus, Fs, dFdus = self._grad_pullback_split(us)

        k = self._num_layers
        gamma, beta = self._gammas[k], self._betas[k]
        grad_negloginds = self._grad_neglogsmoothind(gamma, Fs)[1]
        grad_negloginds = grad_negloginds[:, None] * dFdus
        # TODO: figure out what the correct value is here. 
        # also probably a good idea to add this to the logging output.
        grad_negloginds[grad_negloginds.isnan()] = 0.0

        neglogbridges = self._eval_neglogbridge(neglogref_us, neglogfus, Fs)

        # Compute gradient w.r.t. u
        grad_neglogbridges = (
            (1.0 - beta) * grad_neglogref_us
            + beta * grad_neglogfus
            + grad_negloginds
        )
        grad_neglogbridges = torch.nan_to_num(grad_neglogbridges)
        # Change variable such that gradient is w.r.t. r
        grad_neglogbridges = self._grad_chain(grad_neglogbridges, dudrs)

        return neglogbridges, grad_neglogbridges

    def _compute_log_weights(
        self,
        neglogref_us: Tensor,
        neglogfus: Tensor, 
        Fs: Tensor, 
        neglogfus_dirt: Tensor
    ) -> Tensor:
        """Returns the logarithm of the ratio between the next bridging 
        density and the current bridging density.
        """
        neglogweights = self._eval_neglogratio_funcs["aratio"](
            neglogref_us,
            neglogfus, 
            Fs, 
            neglogfus_dirt
        )
        return -neglogweights

    def _update(self, us: Tensor, neglogfus_dirt: Tensor) -> Tuple[Tensor, Tensor]:
        
        if not self._initialised:
            raise Exception("Need to call self.initialise().")
        
        neglogref_us = self._reference._eval_potential_unnormalised(us)[0]
        neglogfus, Fs = self._eval_pullback_split(us)

        neglogbridges = self._eval_neglogbridge(
            neglogref_us,
            neglogfus,
            Fs,
            num_layers=self._num_layers-1
        )

        log_weights = self._compute_log_weights(
            neglogref_us,
            neglogfus, 
            Fs, 
            neglogfus_dirt
        )

        return log_weights, neglogbridges

    def _get_diagnostics(
        self, 
        log_weights: Tensor | None,
        neglogfus: Tensor | None,
        neglogfus_dirt: Tensor | None
    ) -> List[str]:
        
        msg = [
            f"Gamma: {self._gammas[self._num_layers]:.4f}",
            f"Beta: {self._betas[self._num_layers]:.4f}"
        ]
        
        if (isinstance(log_weights, NoneType) 
            or isinstance(neglogfus, NoneType)
            or isinstance(neglogfus_dirt, NoneType)): 
            return msg

        dhell = estimate_dhell(neglogfus_dirt, neglogfus)
        ess = estimate_ess_ratio(log_weights)
        msg += [f"DHell: {dhell:.4f}", f"ESS: {ess:.4f}"]
        return msg


class SigmoidSmoothing(SmoothedIndicator):
    r"""Uses a sigmoid function in place of an indicator function.

    This bridge must be used with a `RareEventFunc` as the target 
    function.

    Parameters
    ----------
    gammas:
        A sequence of values, $\{\gamma_{k}\}_{k=1}^{N}$, which define 
        the sigmoid functions.
    betas:
        A sequence of values, $\{\beta_{k}\}_{k=1}^{N}$, to use to 
        temper the density of the parameter. The final value must be 
        equal to 1. If these are not provided, a value of $\beta_{k}=1$ 
        will be used when defining all intermediate densities.

        If a single value is provided for either `gammas` or `betas`, 
        it is used for every intermediate density, and the number of 
        intermediate densities is determined by the length of the other 
        sequence.

    Notes
    -----
    This bridge is used in rare event estimation problems to 
    approximate the optimal biasing density, which takes the form
    $$
        \pi^{*}(\theta) \propto \pi(\theta)\mathbb{I}_{\mathcal{F}}(\theta), 
        \qquad \textrm{where } \mathcal{F} := \{\theta : F(\theta) \geq z\}.
    $$
    In the above, $\theta$ denotes a set of parameters with density 
    $\pi(\cdot)$, $F(\cdot)$ denotes the system response function, and 
    $z$ denotes a (scalar-valued) rare event threshold.
    
    The intermediate densities generated using this approach take the 
    form [@Cui2023]
    $$
        \pi_{k}(\theta) \propto (Q_{\sharp}\rho(\theta))^{1-\beta_{k}}
            \pi(\theta)^{\beta_{k}}g_{\gamma_{k}}(\theta).
    $$
    In the above, $Q_{\sharp}\rho(\cdot)$ denotes the pushforward of 
    the reference density, $\rho(\cdot)$, under the preconditioner, 
    $Q(\cdot)$, and $g_{\gamma_{k}}(\cdot)$ denotes the sigmoid 
    function, which is defined as
    $$
        g_{\gamma_{k}}(\theta) := 
            (1 + \exp(-\gamma_{k}(F(\theta) - z)))^{-1}.
    $$
    The sequences $\{\beta_{k}\}_{k=1}^{N}$ and 
    $\{\gamma_{k}\}_{k=1}^{N}$ must satisfy 
    $0 \leq \gamma_{1} \leq \cdots \leq \gamma_{N}$ and
    $0 \leq \beta_{1} \leq \cdots \leq \beta_{N} = 1$.

    """
    
    def _neglogsmoothind(self, gamma: float, Fs: Tensor) -> Tensor:
        lsfs = self._target_func._threshold - Fs  # type: ignore
        # Evaluate numerically stable sigmoid
        neglogsigmoids = torch.nn.functional.softplus(gamma * lsfs)
        return neglogsigmoids

    def _grad_neglogsmoothind(self, gamma: float, Fs: Tensor) -> Tuple[Tensor, Tensor]:
        lsfs = self._target_func._threshold - Fs  # type: ignore
        neglogsigmoids = torch.nn.functional.softplus(gamma * lsfs)
        grad_neglogsigmoids = -gamma * torch.sigmoid(gamma * lsfs)
        return neglogsigmoids, grad_neglogsigmoids
    

class GaussianSmoothing(SmoothedIndicator):
    r"""Uses a Gaussian CDF in place of an indicator function.

    This bridge must be used with a `RareEventFunc` as the target 
    function.

    Parameters
    ----------
    gammas:
        A sequence of values, $\{\gamma_{k}\}_{k=1}^{N}$, which define 
        the Gaussian CDFs to be used.
    betas:
        A sequence of values, $\{\beta_{k}\}_{k=1}^{N}$, to use to 
        temper the density of the parameter. The final value must be 
        equal to 1. If these are not provided, a value of $\beta_{k}=1$ 
        will be used when defining all intermediate densities.

        If a single value is provided for either `gammas` or `betas`, 
        it is used for every intermediate density, and the number of 
        intermediate densities is determined by the length of the other 
        sequence.

    Notes
    -----
    This bridge is used in rare event estimation problems to 
    approximate the optimal biasing density, which takes the form
    $$
        \pi^{*}(\theta) \propto \pi(\theta)\mathbb{I}_{\mathcal{F}}(\theta), 
        \qquad \textrm{where } \mathcal{F} := \{\theta : F(\theta) \geq z\}.
    $$
    In the above, $\theta$ denotes a set of parameters with density 
    $\pi(\cdot)$, $F(\cdot)$ denotes the system response function, and 
    $z$ denotes a (scalar-valued) rare event threshold.
    
    The intermediate densities generated using this approach take the 
    form [@Cui2023]
    $$
        \pi_{k}(\theta) \propto (Q_{\sharp}\rho(\theta))^{1-\beta_{k}}
            \pi(\theta)^{\beta_{k}}g_{\gamma_{k}}(\theta).
    $$
    In the above, $Q_{\sharp}\rho(\cdot)$ denotes the pushforward of 
    the reference density, $\rho(\cdot)$, under the preconditioner, 
    $Q(\cdot)$, and $g_{\gamma_{k}}(\cdot)$ is defined as 
    $$
        g_{\gamma_{k}}(\theta) := 
            \frac{1}{2}\left(1 + \operatorname{erf}(\gamma_{k}(F(\theta) - z))\right).
    $$
    The sequences $\{\beta_{k}\}_{k=1}^{N}$ and 
    $\{\gamma_{k}\}_{k=1}^{N}$ must satisfy 
    $0 \leq \gamma_{1} \leq \cdots \leq \gamma_{N}$ and
    $0 \leq \beta_{1} \leq \cdots \leq \beta_{N} = 1$.

    """

    def _neglogsmoothind(self, gamma: float, Fs: Tensor) -> Tensor:
        xs = math.sqrt(2.0) * gamma * (Fs - self._target_func._threshold)  # type: ignore
        neglogcdfs = -torch.special.log_ndtr(xs)
        return neglogcdfs

    def _grad_neglogsmoothind(self, gamma: float, Fs: Tensor) -> Tuple[Tensor, Tensor]:
        xs = math.sqrt(2.0) * gamma * (Fs - self._target_func._threshold)  # type: ignore
        neglogcdfs = -torch.special.log_ndtr(xs)
        logpdfs = -0.5 * xs.square() - 0.5 * math.log(2.0 * math.pi)
        grad_neglogcdfs = -math.sqrt(2.0) * gamma * torch.exp(logpdfs + neglogcdfs)
        return neglogcdfs, grad_neglogcdfs