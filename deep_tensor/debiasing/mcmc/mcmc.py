import logging

import torch
from torch import Tensor

from .kernel import Kernel
from ..stats import estimate_iact


logger = logging.getLogger(__name__)


class MarkovChain(object):
    """Stores a Markov chain constructed by an MCMC sampler.
    
    Parameters
    ----------
    n:
        The final length of the chain.
    dim:
        The dimension of the state space.
    
    """

    def __init__(
        self, 
        num_steps: int, 
        num_chains: int,
        dim: int, 
        device: torch.device,
        dtype: torch.dtype
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        self._xs = torch.zeros((num_chains, num_steps, dim), **factory_kwargs)
        self._potentials = torch.zeros((num_chains, num_steps), **factory_kwargs)
        self._n = num_steps
        self._num_steps = 0
        self._num_acceptances = torch.zeros((num_chains,), **factory_kwargs)
        return
    
    @property
    def _acceptance_rates(self) -> Tensor:
        return self._num_acceptances / self._num_steps
    
    @property 
    def _current_state(self) -> Tensor:
        return self._xs[self._num_steps-1]
    
    @property 
    def _current_potential(self) -> Tensor:
        return self._potentials[self._num_steps-1]
    
    def _add_state(
        self, 
        xs: Tensor, 
        potentials: Tensor, 
        acceptances: Tensor
    ) -> None:
        """Adds a new state to the end of the Markov chain."""
        self._xs[:, self._num_steps, :] = xs 
        self._potentials[:, self._num_steps] = potentials 
        self._num_acceptances += acceptances
        self._num_steps += 1 
        return
    
    def _print_progress(self) -> None:
        diagnostics = [
            f"Iteration: {self._num_steps:>5f}", 
            # f"Acceptance rate: {self._acceptance_rates}"
        ]
        logger.debug(" | ".join(diagnostics))
        return


class MCMCResult(object):
    r"""An object containing a constructed Markov chain.
    
    Attributes
    ----------
    xs: Tensor
        An $m \times n \times k$ tensor, where $m$ denotes the number 
        of chains, $n$ denotes the length of each chain, and $k$ 
        denotes the number of parameters. Element `xs[i, j, :]` 
        contains the $j$th sample of chain $i$.
    potentials: Tensor
        An $m \times n$ matrix containing the potential function 
        associated with the target density evaluated at each sample of 
        each chain.
    acceptance_rates: Tensor
        An $m$-dimensional vector containing the acceptance rate of 
        each chain.
    iacts: Tensor
        An $m \times k$ matrix containing estimates of the integrated 
        autocorrelation time (IACT) of each parameter in each chain.
    ess: Tensor
        An $m \times k$ matrix containing estimates of the ratio of 
        the effective sample size (ESS) to the length of the chain 
        (that is, the reciprocal of the IACT) for each parameter in 
        each chain.

    Notes
    -----
    The IACT for each parameter is estimated using the monotone 
    sequence estimator outlined in @Geyer2011.
    
    """
    def __init__(self, chain: MarkovChain):
        self._num_chains, self._num_steps, self._dim = chain._xs.shape
        self.xs = chain._xs
        self.potentials = chain._potentials
        self.acceptance_rates = chain._acceptance_rates
        self.iacts = torch.vstack([
            estimate_iact(self.xs[i]) for i in range(self._num_chains)
        ])
        self.ess = 1.0 / self.iacts
        return


class MCMC(object):
    """An object used to run an MCMC sampler.
    
    Parameters
    ----------
    kernel: 
        The transition kernel to use.

    """

    def __init__(self, kernel: Kernel):
        self._kernel = kernel
        return
    
    @property 
    def _acceptance_rates(self) -> Tensor:
        return self._kernel._acceptance_rates
    
    def run(
        self, 
        r0s: Tensor, 
        num_steps: int,
        num_warmup: int = 0
    ) -> MCMCResult:
        r"""Runs the MCMC sampler.
        
        Parameters
        ----------
        r0s:
            An $n \times d$ matrix (where $n$ denotes the number of 
            chains to run) containing the starting point for each chain 
            (in the domain of the reference distribution).
        num_steps:
            The number of steps to run each chain for (excluding 
            warm-up steps).
        num_warmup: 
            The number of warm-up (also referred to as burn-in) steps 
            to take for each chain. These corresponding states are 
            discarded from the results.

        Returns
        -------
        res:
            An `MCMCResult` object containing the simulated Markov 
            chain.
        
        """
        
        self._r0s: Tensor = torch.atleast_2d(r0s)
        self._num_chains = self._r0s.shape[0]
        self._num_steps = num_steps
        self._num_warmup = num_warmup

        self._kernel._initialise(self._r0s)
        
        for _ in range(self._num_warmup):
            self._kernel._step()

        self._chain = MarkovChain(
            self._num_steps, 
            self._num_chains, 
            self._kernel._dim, 
            device=self._r0s.device,
            dtype=self._r0s.dtype
        )
        
        for _ in range(self._num_steps):
            xs, potentials, acceptances = self._kernel._step()
            self._chain._add_state(xs, potentials, acceptances)

        res = MCMCResult(self._chain)
        return res