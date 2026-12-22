import logging
import math
import time
from typing import Callable, Dict, List, Tuple

import torch
from torch import Tensor

from .dirt_options import DIRTOptions
from .sirt import SIRT, SUBSET2DIRECTION
from ..bridging_densities import Bridge, Tempering
from ..ftt import Direction, FTT
from ..preconditioners import Preconditioner
from ..references import GaussianReference, Reference, UniformReference
from ..subspaces import Subspace, FullSpace
from ..target_functions import TargetFunc
from ..tools import estimate_dhell
from ..tools.logs import format_time


logger = logging.getLogger("deep_tensor.dirt")

LOG2PI = math.log(2.0*math.pi)


class DIRT():
    r"""Deep (squared) inverse Rosenblatt transport.

    Parameters
    ----------
    target_func:
        The target function. In most cases, this should be a 
        `TargetFunc` object which returns the negative logarithm of the 
        (unnormalised) target density. If a callable is provided 
        instead, it is wrapped in a `TargetFunc` (with 
        `vectorised=True`).
    preconditioner:
        An initial guess as to the mappings between the reference 
        random variable and the target random variable.
    ftt:
        A functional tensor train object (used to construct each layer 
        of the DIRT).
    bridge: 
        An object used to generate the ratio functions to approximate 
        at each layer of the DIRT construction. If not specified, a 
        `Tempering` object with the default settings is used.
    subspace:
        A (low-dimensional) subspace within which to construct each 
        layer of the DIRT. If not specified, a `FullSpace` (*i.e.,* no 
        dimension reduction) is used.
    options: 
        Options which control the DIRT construction process. If not 
        specified, a `DIRTOptions` object with the default settings is 
        used.

    Attributes
    ----------
    dim:
        The dimension of the target density.
    device:
        The device on which the DIRT is stored (this is the device of 
        the basis of `ftt`).
    dtype:
        The floating point type of the DIRT (this is the dtype of the 
        basis of `ftt`).
    reference:
        The reference density.
    num_layers:
        The number of layers of the approximation.
    log_z:
        The DIRT estimate of the normalising constant of the target 
        density.
    subspace_dims:
        The dimensions of the subspaces within which each layer of the 
        DIRT is constructed.
    num_eval_construction:
        The total number of evaluations of the target function made 
        during DIRT construction, excluding evaluations made for 
        diagnostic purposes.
    num_eval:
        The total number of evaluations of the target function made 
        during DIRT construction, including evaluations made for 
        diagnostic purposes.
    num_grad:
        The total number of evaluations of the gradient of the target 
        function made during DIRT construction (these are only required 
        when constructing a `LikelihoodInformedSubspace`).
    dhells:
        Importance sampling estimates of the Hellinger distances 
        between the DIRT approximation and the corresponding bridging 
        density at each layer of the DIRT construction. Each element is 
        `None` if `DIRTOptions.num_error_samples=0`.
    dhell_ratios:
        Importance sampling estimates of the Hellinger distances 
        between each ratio function and its SIRT approximation. Each 
        element is `None` if `DIRTOptions.num_error_samples_ratio=0`.
    dhell_ratios_red: 
        Importance sampling estimates of the Hellinger distances 
        between each reduced ratio function and its SIRT approximation. 
        Each element is `None` if 
        `DIRTOptions.num_error_samples_ratio_red=0`.

    Notes
    -----
    The device and dtype of the DIRT are determined by the basis used 
    to construct `ftt`. For example, to construct a DIRT in double 
    precision on a GPU, use
    ```python
    basis = dt.Lagrange1(num_elems=30, device="cuda", dtype=torch.float64)
    ftt = dt.FTT(basis)
    ```
    Any tensors held by the preconditioner should be on the same 
    device and have the same dtype. If a reduced subspace is provided, 
    it will be converted to the device and dtype of the DIRT 
    automatically. The target function will be evaluated at samples 
    with this device and dtype. Tensors passed to the methods of the 
    DIRT are converted to its device and dtype.
    
    """

    def __init__(
        self, 
        target_func: TargetFunc,
        preconditioner: Preconditioner,
        ftt: FTT, 
        bridge: Bridge | None = None,
        subspace: Subspace | None = None,
        options: DIRTOptions | None = None
    ):

        if not isinstance(target_func, TargetFunc):
            target_func = TargetFunc(target_func)
        if subspace is None:
            subspace = FullSpace(preconditioner.dim)
        if bridge is None:
            bridge = Tempering()
        if options is None:
            options = DIRTOptions()

        self.dim: int = preconditioner.dim
        self.reference: Reference = preconditioner.reference
        self._target_func = target_func
        self._preconditioner = preconditioner
        self._domain = self.reference._domain
        self._ftt = ftt
        self._bridge = bridge
        self._bridge._initialise(preconditioner, target_func)
        self._subspace = subspace
        self._subspace._to(**self._factory_kwargs)
        self._subspaces: Dict[int, Subspace] = {-1: subspace}
        self._ratio_type = options.ratio_type 
        self._num_error_samples = options.num_error_samples
        self._num_error_samples_ratio = options.num_error_samples_ratio
        self._num_error_samples_ratio_red = options.num_error_samples_ratio_red
        self._defensive = options.defensive
        self._cdf_tol = options.cdf_tol
        self._sirts: Dict[int, SIRT] = {}
        self._dhell_ratios: Dict[int, float | None] = {}
        self._dhells: Dict[int, float | None] = {}

        if self._bridge._is_adaptive and self._num_error_samples == 0:
            msg = (
                "The bridging densities are being chosen adaptively, "
                "which requires a non-zero number of error samples. "
                "Either pre-specify the bridging densities or set "
                "num_error_samples to a positive number (ideally at "
                "least 100)."
            )
            raise Exception(msg)

        reduced_space = not isinstance(self._subspace, FullSpace) 
        gaussian_ref = isinstance(self.reference, GaussianReference)
        if reduced_space and not gaussian_ref:
            msg = (
                "Constructing a DIRT object in a reduced space "
                "currently requires a Gaussian reference density."
            )
            raise Exception(msg)

        self._build()
        return

    @property
    def device(self) -> torch.device:
        return self._ftt.device
    
    @property
    def dtype(self) -> torch.dtype:
        return self._ftt.dtype
    
    @property
    def _factory_kwargs(self) -> Dict:
        return {"device": self.device, "dtype": self.dtype}

    @property 
    def _num_eval_sirt(self) -> int:
        sirt_evals = [
            self._sirts[k]._num_eval * max(self._subspaces[k]._num_comp, 1) 
            for k in self._sirts
        ]
        return sum(sirt_evals)
    
    @property 
    def _num_eval_subspace(self) -> int:
        return sum([self._subspaces[k]._num_eval for k in self._subspaces])
    
    @property 
    def _num_eval_diagnostic(self) -> int:
        num_eval = (
            self._num_error_samples * (self.num_layers + 1)
            + self._num_error_samples_ratio * self.num_layers
            + self._num_error_samples_ratio_red * self.num_layers
        )
        return num_eval
    
    @property 
    def _num_grad_subspace(self) -> int:
        return sum([self._subspaces[k]._num_eval_grad for k in self._subspaces])
    
    @property 
    def num_layers(self) -> int:
        return self._bridge._num_layers

    @num_layers.setter
    def num_layers(self, value: int) -> None:
        self._bridge._num_layers = value 
        return

    @property
    def log_z(self) -> float:

        if not self._sirts.keys():
            return 0.0

        if isinstance(self.reference, UniformReference):
            if self._ratio_type == "eratio":
                return math.log(self._sirts[self.num_layers-1]._z)
            return sum([math.log(self._sirts[k]._z) for k in self._sirts])

        # Correct estimate arising from use of unnormalised Gaussian 
        # reference distribution, and possibly dimension reduction 
        log_z = 0.0
        if self._ratio_type == "eratio":
            dim_red = self._subspaces[self.num_layers-1]._dim_red
            log_z += (
                # Normalising constant for final DIRT layer
                math.log(self._sirts[self.num_layers-1]._z)
                # Dimension reduction correction
                - (0.5 * dim_red - 0.5 * self.dim) * LOG2PI
            )
            if self.num_layers > 1:
                # Unnormalised reference correction
                log_z -= 0.5 * self.dim * LOG2PI
        elif self._ratio_type == "aratio":
            log_z = sum([math.log(self._sirts[k]._z) for k in self._sirts])
            # Unnormalised reference correction
            log_z -= (self.num_layers-1) * 0.5 * self.dim * LOG2PI
            # Dimension reduction correction
            for k in range(self.num_layers):
                dim_red_k = self._subspaces[k]._dim_red
                log_z -= (0.5 * dim_red_k - 0.5 * self.dim) * LOG2PI

        return log_z

    @property 
    def subspace_dims(self) -> List:
        return [self._subspaces[k]._dim_red for k in range(self.num_layers)]

    @property 
    def num_eval_construction(self) -> int:
        sirt_evals = [
            self._sirts[k]._num_eval_construction 
            * max(self._subspaces[k]._num_comp, 1) 
            for k in self._sirts
        ]
        num_eval_sirt = sum(sirt_evals) 
        return num_eval_sirt + self._num_eval_subspace

    @property
    def num_eval(self) -> int:
        evals = (
            self._num_eval_sirt 
            + self._num_eval_subspace 
            + self._num_eval_diagnostic
        )
        return evals

    @property 
    def num_grad(self) -> int:
        return self._num_grad_subspace

    @property 
    def dhells(self) -> List:
        return [self._dhells[k] for k in range(self.num_layers)]

    @property
    def dhell_ratios(self) -> List:
        return [self._dhell_ratios[k] for k in range(self.num_layers)]

    @property
    def dhell_ratios_red(self) -> List:
        return [self._sirts[k]._dhell for k in range(self.num_layers)]
  
    def _grad_neglogbridge(self, rs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluates the gradient of the negative logarithm of the 
        current bridging density with respect to the reference random 
        variable.

        Parameters
        ----------
        rs:
            An n * d matrix containing a set of samples from the domain 
            of the reference density.
        
        Returns
        -------
        neglogref_rs:
            An n-dimensional vector containing the negative logarithm 
            of the reference density evaluated at each sample in `rs`.
        neglogbridges:
            An n-dimensional vector containing the current bridging 
            density evaluated at each sample in `rs` after the current 
            IRT mapping is applied.
        grad_neglogbridges:
            An n * d matrix containing the gradient of the negative 
            logarithm of the composition of the current IRT mapping and 
            the current bridging density, evaluated at each sample in 
            `rs`.

        """
        neglogref_rs = self.reference.eval_potential(rs)[0]
        us, neglogfus, dudrs = self._jac_irt_reference(rs)        
        neglogbridges, grad_neglogbridges = self._bridge._grad_neglogbridge(us, dudrs)
        return neglogref_rs, neglogbridges, grad_neglogbridges

    def _eval_neglogratio(self, rs: Tensor) -> Tensor:
        """Evaluates the negative logarithm of the current ratio 
        function at a set of samples from the reference domain.

        Parameters
        ----------
        rs:
            An n * d matrix containing a set of samples in the 
            reference domain.
        
        Returns
        -------
        neglogratios:
            An n-dimensional vector containing the composition of the 
            current IRT mapping and the ratio function evaluated at 
            each sample in `rs`.
        
        """
        us, neglogfus_dirt = self._eval_irt_reference(rs)
        neglogratios = self._bridge._eval_neglogratio(
            self._ratio_type, 
            rs, us, 
            neglogfus_dirt
        )
        return neglogratios
    
    def _grad_neglogratio(self, rs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluates the gradient of the negative logarithm of the 
        current ratio function with respect to the reference random 
        variable.
        """
        us, neglogfus, dudrs = self._jac_irt_reference(rs)
        if self._ratio_type == "eratio":
            grad_neglogfus = self._grad_potential_reference(rs)[1]
        else:
            grad_neglogfus = None
        neglogratios, grad_neglogratios = self._bridge._grad_neglogratio(
            self._ratio_type,
            rs, us, 
            neglogfus, 
            grad_neglogfus,
            dudrs
        )
        return neglogfus, neglogratios, grad_neglogratios
    
    def _eval_neglogprofile(self, rs: Tensor) -> Tensor:
        """Evaluates the negative logarithm of the profile function.
        
        Parameters
        ----------
        rs:
            An n * d matrix containing a set of samples from the 
            reference domain.
        
        Returns
        -------
        neglogprofiles:
            An n-dimensional vector containing the negative logarithm 
            of the profile function evaluated at each sample in rs.
            
        """
        subspace = self._subspaces[self.num_layers]
        neglogprofiles = subspace._eval_neglogprofile(self._eval_neglogratio, rs)
        return neglogprofiles

    def _get_new_layer(self) -> None:
        """Constructs a new SIRT to add to the current composition of 
        SIRTs.
        """
        k = self.num_layers
        if self._subspace._is_fixed and k > 0:
            ftt = self._sirts[k-1]._ftt._clone()
        else:
            # If the subspace has changed, it is nontrivial to use 
            # information from the previous FTT
            ftt = self._ftt._clone() 
        self._subspaces[k] = self._subspaces[k-1]._clone()
        self._subspaces[k]._update(self._grad_neglogratio, self.reference)
        self._sirts[k] = SIRT(
            self._eval_neglogprofile, 
            ftt, 
            self._subspaces[k]._dim_red,
            self.reference, 
            self._defensive, 
            self._cdf_tol,
            self._num_error_samples_ratio_red
        )
        dhell_ratio = self._estimate_dhell_ratio(self._num_error_samples_ratio)
        self._dhell_ratios[k] = dhell_ratio
        return

    def _estimate_dhell_ratio(self, num_samples: int) -> float | None:
        if num_samples == 0:
            return None
        rs = self.reference.random(num_samples, self.dim, **self._factory_kwargs)
        us, neglogratios_dirt = self._eval_irt_reference_i(rs, self.num_layers, subset="first")
        neglogratios_exact = self._eval_neglogratio(us)
        dhell_ratio = estimate_dhell(neglogratios_dirt, neglogratios_exact)
        return float(dhell_ratio)

    def _print_progress(
        self,
        log_weights: Tensor | None, 
        neglogfus: Tensor | None, 
        neglogfus_dirt: Tensor | None,
        cum_time: float
    ) -> None:
        msg = [
            f"Iter: {self.num_layers+1:=2}",
            f"Cum. Fevals: {self.num_eval:=.2e}",
            f"Cum. Time: {cum_time:=.2e} s"
        ]
        msg += self._bridge._get_diagnostics(
            log_weights, 
            neglogfus, 
            neglogfus_dirt
        )
        logger.info(" | ".join(msg))
        return
    
    def _build(self) -> None:
        """Constructs the DIRT object to approximate the target function."""
        
        t0 = time.time()

        while True:
            
            if self._num_error_samples > 0:
                rs = self.reference.random(
                    self._num_error_samples, self.dim, 
                    **self._factory_kwargs
                )
                us, neglogfus_dirt = self._eval_irt_reference(rs)
                log_weights, neglogbridges = self._bridge._update(us, neglogfus_dirt)
                dhell = float(estimate_dhell(neglogfus_dirt, neglogbridges))
            else:
                log_weights = None
                neglogbridges = None
                neglogfus_dirt = None
                dhell = None

            if self.num_layers > 0:
                self._dhells[self.num_layers-1] = dhell

            if logger.isEnabledFor(logging.INFO):
                cum_time = time.time() - t0
                self._print_progress(
                    log_weights, 
                    neglogbridges, 
                    neglogfus_dirt, 
                    cum_time
                )

            self._get_new_layer()
            self.num_layers += 1
            if self._bridge._is_last:
                break

        info_msgs = [
            "DIRT construction complete.",
            f"Layers: {self.num_layers}.",
            f"Total function evaluations: {self.num_eval:,}."
        ]

        if self._num_error_samples > 0:
            rs = self.reference.random(
                self._num_error_samples, self.dim, 
                **self._factory_kwargs
            )
            us, neglogfus_dirt = self._eval_irt_reference(rs)
            neglogfus = self._bridge._eval_pullback(us)
            dhell = estimate_dhell(neglogfus_dirt, neglogfus)
            self._dhells[self.num_layers-1] = float(dhell)
            info_msgs += [f"DHell: {dhell:.4f}."]
        else:
            self._dhells[self.num_layers-1] = None

        t1 = time.time()
        info_msgs += [f"Total time: {format_time(t1-t0)}."]

        for msg in info_msgs:
            logger.info(f" • {msg}")
        
        return

    def _eval_rt_reference_i(
        self,
        us: Tensor,
        i: int,
        subset: str
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates the i-th reduced Rosenblatt transport mapping 
        embedded into a larger linear mapping.
        
        Parameters
        ----------
        us:
            An n * d matrix containing a set of samples at which to 
            evaluate the Rosenblatt transport.
        i:
            The index of the (reduced) SIRT whose Rosenblatt transport 
            should be evaluated.
        subset: 
            Whether `us` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).

        Returns
        -------
        rs:
            An n * d matrix containing the corresponding samples after 
            applying the Rosenblatt transport.
        neglogfrs:
            An n-dimensional vector containing the pullback of the 
            reference density under the Rosenblatt transport evaluated 
            at each of the samples in `us`.

        """

        us_red = self._subspaces[i]._eval_red2coef(us)
        us_comp = self._subspaces[i]._eval_comp2coef(us)

        zs_red = self._sirts[i]._eval_rt(us_red, subset)
        neglogfrs_red = self._sirts[i]._eval_potential(us_red, subset)
        rs_red = self.reference.invert_cdf(zs_red)
        rs_red = self._subspaces[i]._eval_coef2red(rs_red)

        rs_comp = self._subspaces[i]._eval_coef2comp(us_comp)
        neglogfrs_comp = self.reference.eval_potential(us_comp)[0]

        rs = rs_red + rs_comp 
        neglogfrs = neglogfrs_red + neglogfrs_comp

        return rs, neglogfrs
    
    def _eval_rt_reference(
        self,
        us: Tensor,
        subset: str,
        num_layers: int | None = None 
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates the deep Rosenblatt transport for the pullback of 
        the target density under the preconditioning map.
        """
        if num_layers is None:
            num_layers = self.num_layers
        rs = us.clone()
        neglogfus = rs.new_zeros(rs.shape[0])
        for i in range(num_layers):
            rs, neglogsirts = self._eval_rt_reference_i(rs, i, subset)
            neglogrefs = self.reference.eval_potential(rs)[0]
            neglogfus += neglogsirts - neglogrefs
        neglogrefs = self.reference.eval_potential(rs)[0]
        neglogfus += neglogrefs
        return rs, neglogfus
    
    def _eval_irt_reference_i(
        self, 
        rs: Tensor, 
        i: int, 
        subset: str
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates the i-th reduced inverse Rosenblatt transport 
        mapping embedded into a larger linear mapping.
        
        Parameters
        ----------
        rs:
            An n * d matrix containing a set of samples at which to 
            evaluate the inverse Rosenblatt transport.
        i:
            The index of the (reduced) SIRT whose inverse Rosenblatt 
            transport should be evaluated.
        subset: 
            Whether `rs` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).

        Returns
        -------
        us:
            An n * d matrix containing the corresponding samples after 
            applying the inverse Rosenblatt transport.
        neglogfus:
            An n-dimensional vector containing the pushforward of the 
            reference density under the inverse Rosenblatt transport 
            evaluated at each of the samples in `us`.

        """
        
        rs_red = self._subspaces[i]._eval_red2coef(rs)
        rs_comp = self._subspaces[i]._eval_comp2coef(rs)

        rs_red = self.reference._project_to_domain(rs_red)
        rs_comp = self.reference._project_to_domain(rs_comp)

        zs_red = self.reference.eval_cdf(rs_red)[0]
        ws_red, neglogfus_red = self._sirts[i]._eval_irt(zs_red, subset)
        us_red = self._subspaces[i]._eval_coef2red(ws_red)
        
        us_comp = self._subspaces[i]._eval_coef2comp(rs_comp)
        neglogfus_comp = self.reference.eval_potential(rs_comp)[0]

        us = us_red + us_comp
        neglogfus = neglogfus_red + neglogfus_comp

        return us, neglogfus

    def _eval_irt_reference(
        self, 
        rs: Tensor, 
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates the deep inverse Rosenblatt transport for the 
        pullback of the target density under the preconditioning map.
        """
        if num_layers is None:
            num_layers = self.num_layers
        us = rs.clone()
        us = self.reference._project_to_domain(us)
        neglogfus = self.reference.eval_potential(us)[0]
        for i in range(num_layers-1, -1, -1):
            neglogrefs = self.reference.eval_potential(us)[0]
            us, neglogsirts = self._eval_irt_reference_i(us, i, subset)
            neglogfus += neglogsirts - neglogrefs
        return us, neglogfus

    def _jac_irt_reference(
        self, 
        rs: Tensor,
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluates the Jacobian of the IRT mapping without the 
        preconditioner applied.

        Parameters
        ----------
        rs:
            An n * d matrix containing samples from the domain of the 
            reference.
        subset: 
            Whether `rs` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).
        num_layers:
            The number of layers of the IRT mapping (without the 
            preconditioner) to evaluate the Jacobian for.
        
        Returns
        -------
        us:
            An n * d matrix containing the corresponding samples from 
            the reference domain, after applying the IRT mapping 
            without the preconditioner.
        neglogfus:
            An n-dimensional vector containing the pushforward of the 
            reference density under the IRT (without the preconditioner) 
            evaluated at each sample in `us`. 
        dudrs:
            A d * n * d tensor. `dudrs[:, i, :]` contains the Jacobian 
            of the IRT evaluated at `us[i, :]`.
        
        """
        
        num_rs, dim_rs = rs.shape
        rs_flat = rs.flatten()

        def _eval_irt_reference(
            rs: Tensor
        ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
            rs = rs.reshape(num_rs, dim_rs)
            xs, neglogfxs = self._eval_irt_reference(rs, subset, num_layers)
            xs_summed = xs.sum(dim=0)
            return xs_summed, (xs, neglogfxs)
        
        jac = torch.func.jacrev(_eval_irt_reference, has_aux=True)
        dudrs, (us, neglogfus) = jac(rs_flat)
        dudrs = dudrs.reshape(dim_rs, num_rs, dim_rs)
        return us, neglogfus, dudrs

    def _grad_potential_reference(
        self,
        rs: Tensor,
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates the potential of pushforward of the reference 
        density under the current IRT mapping (without the 
        preconditioner) and its gradient.
        """
        
        num_rs, dim_rs = rs.shape
        rs_flat = rs.flatten()

        def _eval_irt_reference(rs: Tensor) -> Tuple[Tensor, Tensor]:
            rs = rs.reshape(num_rs, dim_rs)
            neglogfus = self._eval_irt_reference(rs, subset, num_layers)[1]
            return neglogfus, neglogfus
        
        jac = torch.func.jacrev(_eval_irt_reference, has_aux=True)
        grad_neglogfus, neglogfus = jac(rs_flat)
        return neglogfus, grad_neglogfus

    def _parse_subset(self, subset: str | None) -> str:
        
        if subset is None:
            subset = "first"
        subset = subset.lower()

        if subset == "last" and self.num_layers > 1:
            msg = (
                "When using a DIRT object with more than one layer, it "
                "is not possible to sample from the marginal densities "
                "in the final k variables (where k < d) or the density "
                "of the first (d-k) variables conditioned on the final "
                "k variables. Please reverse the variable ordering, or "
                "construct a DIRT object with a single layer."
            )
            raise Exception(msg)
        if subset not in ("first", "last"):
            msg = (
                f"Invalid subset parameter encountered (subset='{subset}'). "
                "Valid choices are 'first', 'last'."
            )
            raise ValueError(msg)
        
        return subset

    def _check_dimension(self, xs: Tensor) -> None:
        """Checks whether the dimension of a set of samples is 
        compatible with the subspace being used (if marginals are being 
        evaluated, only a FullSpace can be used).
        """
        evaluating_marginal = xs.shape[1] != self.dim
        full_space = isinstance(self._subspace, FullSpace)
        if evaluating_marginal and not full_space:
            msg = (
                "If a reduced subspace is used for the construction of " 
                "a DIRT object, marginals cannot be evaluated."
            )
            raise ValueError(msg)
        return

    def eval_rt(
        self,
        xs: Tensor,
        subset: str | None = None,
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the deep Rosenblatt transport.
        
        Parameters
        ----------
        xs:
            An $n \times k$ matrix of samples from the approximation 
            domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers:
            The number of layers of the deep inverse Rosenblatt 
            transport to push the samples forward under. If not 
            specified, the samples will be pushed forward through all 
            the layers.

        Returns
        -------
        rs:
            An $n \times k$ matrix containing the composition of 
            mappings evaluated at each value of `xs`.
        neglogfxs:
            An $n$-dimensional vector containing the potential function 
            of the pullback of the reference density under the current 
            composition of mappings evaluated at each sample in `xs`.

        """
        
        xs = xs.to(**self._factory_kwargs)
        if num_layers is None:
            num_layers = self.num_layers
        subset = self._parse_subset(subset)
        self._check_dimension(xs)

        us, neglogdet_xs = self._preconditioner.Q_inv(xs, subset)
        rs, neglogfus = self._eval_rt_reference(us, subset, num_layers)
        neglogfxs = neglogfus + neglogdet_xs
        return rs, neglogfxs

    def eval_irt(
        self, 
        rs: Tensor, 
        subset: str | None = None,
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the deep inverse Rosenblatt transport.

        Parameters
        ----------
        rs:
            An $n \times k$ matrix containing samples from the 
            reference domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers: 
            The number of layers of the deep inverse Rosenblatt 
            transport to pull the samples back under. If not specified,
            the samples will be pulled back through all the layers.

        Returns
        -------
        xs:
            An $n \times k$ matrix containing the corresponding samples 
            from the approximation domain, after applying the deep 
            inverse Rosenblatt transport.
        neglogfxs:
            An $n$-dimensional vector containing the potential function
            of the pullback of the reference density under the current 
            composition of mappings, evaluated at each sample in `xs`.

        """
        
        rs = rs.to(**self._factory_kwargs)
        rs = self.reference._project_to_domain(rs)
        if num_layers is None:
            num_layers = self.num_layers
        subset = self._parse_subset(subset)
        self._check_dimension(rs)
        
        us, neglogfus = self._eval_irt_reference(rs, subset, num_layers)
        xs = self._preconditioner.Q(us, subset)[0]
        neglogdet_xs = self._preconditioner.Q_inv(xs, subset)[1]
        neglogfxs = neglogfus + neglogdet_xs
        return xs, neglogfxs
    
    def eval_cirt(
        self, 
        ys: Tensor, 
        rs: Tensor, 
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the conditional inverse Rosenblatt transport.

        Returns the conditional inverse Rosenblatt transport, given a
        set of realisations of $Y$ from the approximation domain,
        evaluated at a set of samples from the reference domain.

        This function can only be used if the DIRT was constructed 
        using a `FullSpace`.
        
        Parameters
        ----------
        ys:
            A matrix containing samples from the approximation domain.
            The matrix should have dimensions $1 \times k$ (if the same 
            realisation of $Y$ is to be used for all samples in `rs`) 
            or $n \times k$ (if a different realisation of $Y$ is to be 
            used for each sample in `rs`).
        rs:
            An $n \times (d-k)$ matrix containing samples from the 
            reference domain.
        subset: 
            Whether `ys` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).
        num_layers:
            The number of layers of the DIRT object to use when 
            evaluating the CIRT. If not specified, all layers will be 
            used.
        
        Returns
        -------
        xs:
            An $n \times (d-k)$ matrix containing the realisations of 
            $X$ corresponding to the values of `rs` after applying the 
            conditional inverse Rosenblatt transport.
        neglogfxs:
            An $n$-dimensional vector containing the potential function 
            of the approximation to the conditional density of 
            $X \mid Y$ evaluated at each sample in `xs`.
    
        """

        ys = ys.to(**self._factory_kwargs)
        rs = rs.to(**self._factory_kwargs)
        ys = torch.atleast_2d(ys)
        rs = torch.atleast_2d(rs)
        n_rs, d_rs = rs.shape
        n_ys, d_ys = ys.shape
        rs = self.reference._project_to_domain(rs)

        if not isinstance(self._subspace, FullSpace):
            msg = (
                "To evaluate the conditional inverse Rosenblatt "
                "transport, a FullSpace must be used."
            )
            raise Exception(msg)
        if d_rs == 0 or d_ys == 0:
            msg = "The dimensions of both 'ys' and 'rs' must be at least 1."
            raise ValueError(msg)
        if d_rs + d_ys != self.dim:
            msg = (
                "The dimensions of 'ys' and 'rs' must sum to the "
                "dimension of the approximation."
            )
            raise ValueError(msg)
        if n_rs != n_ys: 
            if n_ys != 1:
                msg = (
                    "The number of samples in 'ys' and 'rs' (i.e., the "
                    "number of rows) must be equal."
                )
                raise ValueError(msg)
            ys = ys.repeat(n_rs, 1)
        
        subset = self._parse_subset(subset)
        direction = SUBSET2DIRECTION[subset]
        if direction == Direction.FORWARD:
            inds_y = torch.arange(d_ys, device=self.device)
            inds_x = torch.arange(d_ys, self.dim, device=self.device)
        else:
            inds_y = torch.arange(d_rs, self.dim, device=self.device)
            inds_x = torch.arange(d_rs, device=self.device)
        
        # Evaluate marginal RT
        rs_y, neglogfys = self.eval_rt(ys, subset, num_layers)

        # Evaluate joint RT
        rs_yx = rs.new_empty((n_rs, self.dim))
        rs_yx[:, inds_y] = rs_y 
        rs_yx[:, inds_x] = rs
        yxs, neglogfyxs = self.eval_irt(rs_yx, subset, num_layers)
        
        xs = yxs[:, inds_x]
        neglogfxs = neglogfyxs - neglogfys
        return xs, neglogfxs

    def eval_irt_pullback(
        self,
        potential: Callable[[Tensor], Tensor],
        rs: Tensor, 
        subset: str | None = None,
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Evaluates the pullback of a density function.

        This function evaluates $\mathcal{T}^{\sharp}f(r)$, where 
        $\mathcal{T}(\cdot)$ denotes the inverse Rosenblatt transport 
        and $f(\cdot)$ denotes an arbitrary density function.

        Parameters
        ----------
        potential:
            A function that takes an $n \times k$ matrix of samples 
            from the approximation domain, and returns an 
            $n$-dimensional vector containing the potential function 
            associated with $f(\cdot)$ evaluated at each sample.
        rs:
            An $n \times k$ matrix containing a set of samples from the 
            reference domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers: 
            The number of layers of the deep inverse Rosenblatt 
            transport to pull the samples back under. If not specified,
            the samples will be pulled back through all the layers.

        Returns
        -------
        xs:
            An $n \times k$ matrix containing the inverse Rosenblatt 
            transport evaluated at each element in `rs`.
        neglogTfrs:
            An $n$-dimensional vector containing the potential of the 
            pullback function evaluated at each element in `rs`; that 
            is, $-\log(\mathcal{T}^{\sharp}f(r))$.
        neglogfxs:
            An $n$-dimensional vector containing the potential function 
            associated with $f(\cdot)$ evaluated at each element of 
            `xs`; that is, $-\log(f(\mathcal{T}(r)))$.
        
        """
        rs = rs.to(**self._factory_kwargs)
        rs = self.reference._project_to_domain(rs)
        neglogrefs = self.reference.eval_potential(rs)[0]
        xs, neglogfxs_irt = self.eval_irt(rs, subset, num_layers)
        neglogfxs = potential(xs)
        neglogTfrs = neglogfxs + neglogrefs - neglogfxs_irt
        return xs, neglogTfrs, neglogfxs
    
    def eval_cirt_pullback(
        self, 
        potential: Callable[[Tensor], Tensor],
        ys: Tensor,
        rs: Tensor,
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Evaluates the pullback of a conditional density function.

        This function evaluates $\mathcal{T}^{\sharp}f(r \mid y)$, where 
        $\mathcal{T}(\cdot)$ denotes the inverse Rosenblatt transport 
        and $f(\cdot \mid y)$ denotes an arbitrary conditional density 
        function. This function can only be used if the DIRT was 
        constructed using a `FullSpace`.

        Parameters
        ----------
        potential:
            A function that takes an $n \times (d-k)$ matrix of samples 
            from the approximation domain, and returns an 
            $n$-dimensional vector containing the potential function 
            associated with $f(\cdot \mid y)$ evaluated at each sample.
        ys:
            A matrix containing samples from the approximation domain.
            The matrix should have dimensions $1 \times k$ (if the same 
            realisation of $Y$ is to be used for all samples in `rs`) 
            or $n \times k$ (if a different realisation of $Y$ is to be 
            used for each sample in `rs`).
        rs:
            An $n \times (d-k)$ matrix containing a set of samples from 
            the reference domain.
        subset: 
            Whether `ys` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).
        num_layers: 
            The number of layers of the deep inverse Rosenblatt 
            transport to pull the samples back under. If not specified,
            the samples will be pulled back through all the layers.

        Returns
        -------
        xs:
            An $n \times (d-k)$ matrix containing the inverse Rosenblatt 
            transport evaluated at each element in `rs`.
        neglogTfrs:
            An $n$-dimensional vector containing the potential of the 
            pullback function evaluated at each element in `rs`; that 
            is, $-\log(\mathcal{T}^{\sharp}f(r \mid y))$.
        neglogfxs:
            An $n$-dimensional vector containing the potential function 
            associated with $f(\cdot \mid y)$ evaluated at each element 
            of `xs`; that is, $-\log(f(\mathcal{T}(r) \mid y))$.
        
        """
        ys = ys.to(**self._factory_kwargs)
        rs = rs.to(**self._factory_kwargs)
        rs = self.reference._project_to_domain(rs)
        neglogrefs = self.reference.eval_potential(rs)[0]
        xs, neglogfxs_cirt = self.eval_cirt(ys, rs, subset, num_layers)
        neglogfxs = potential(xs)
        neglogTfrs = neglogfxs + neglogrefs - neglogfxs_cirt
        return xs, neglogTfrs, neglogfxs

    def eval_potential(
        self, 
        xs: Tensor,
        subset: str | None = None,
        num_layers: int | None = None
    ) -> Tensor:
        r"""Evaluates the potential function.
        
        Returns the joint potential function, or the marginal potential 
        function for the first $k$ variables or the last $k$ variables,
        corresponding to the pullback of the reference density under a 
        given number of layers of the DIRT.
        
        Parameters
        ----------
        xs:
            An $n \times k$ matrix containing a set of samples from the 
            approximation domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers:
            The number of layers of the current DIRT construction to
            use when computing the potential. If not specified, all 
            layers will be used when computing the potential.

        Returns
        -------
        neglogfxs:
            An $n$-dimensional vector containing the potential function
            of the DIRT approximation to the target density evaluated 
            at each element in `xs`.

        """
        neglogfxs = self.eval_rt(xs, subset, num_layers)[1]
        return neglogfxs
    
    def eval_pdf(
        self, 
        xs: Tensor,
        subset: str | None = None,
        num_layers: int | None = None
    ) -> Tensor: 
        r"""Evaluates the density function.
        
        Returns the joint density function, or the marginal density 
        function for the first $k$ variables or the last $k$ variables,
        corresponding to the pullback of the reference density under 
        a given number of layers of the DIRT.
        
        Parameters
        ----------
        xs:
            An $n \times k$ matrix containing a set of samples from the 
            approximation domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers:
            The number of layers of the current DIRT construction to 
            use. If not specified, all layers will be used when 
            evaluating the density function.

        Returns
        -------
        fxs:
            An $n$-dimensional vector containing the value of the 
            approximation to the target density evaluated at each 
            element in `xs`.
        
        """
        neglogfxs = self.eval_potential(xs, subset, num_layers)
        fxs = torch.exp(-neglogfxs)
        return fxs

    def eval_potential_cond(
        self, 
        ys: Tensor, 
        xs: Tensor, 
        subset: str = "first",
        num_layers: int | None = None
    ) -> Tensor:
        r"""Evaluates the conditional potential function.

        Returns the conditional potential function evaluated
        at a set of samples in the approximation domain.

        This function can only be used if the DIRT was constructed 
        using a `FullSpace`.
        
        Parameters
        ----------
        ys:
            A matrix containing samples from the approximation domain.
            The matrix should have dimensions $1 \times k$ (if the same 
            realisation of $Y$ is to be used for all samples in `xs`) 
            or $n \times k$ (if a different realisation of $Y$ is to be 
            used for each sample in `xs`).
        xs:
            An $n \times (d-k)$ matrix containing samples from the 
            approximation domain.
        subset: 
            Whether `ys` corresponds to the first $k$ variables 
            (`subset='first'`) of the approximation, or the last $k$ 
            variables (`subset='last'`).
        num_layers:
            The number of layers of the deep inverse Rosenblatt 
            transport to push the samples forward under. If not 
            specified, the samples will be pushed forward through all 
            the layers.
        
        Returns
        -------
        neglogfxs:
            An $n$-dimensional vector containing the potential function 
            of the approximation to the density of $X \mid Y$ 
            evaluated at each sample in `xs`.
    
        """

        ys = ys.to(**self._factory_kwargs)
        xs = xs.to(**self._factory_kwargs)
        
        ys = torch.atleast_2d(ys)
        xs = torch.atleast_2d(xs)

        n_xs, d_xs = xs.shape
        n_ys, d_ys = ys.shape

        if d_xs == 0 or d_ys == 0:
            msg = "The dimensions of both 'ys' and 'xs' must be at least 1."
            raise ValueError(msg)
        
        if d_xs + d_ys != self.dim:
            msg = ("The dimensions of 'ys' and 'xs' must sum " 
                   + "to the dimension of the approximation.")
            raise ValueError(msg)

        if n_xs != n_ys: 
            if n_ys != 1:
                msg = ("The number of samples in 'ys' and 'xs' "
                       + "(i.e., the number of rows) must be equal.")
                raise ValueError(msg)
            ys = ys.repeat(n_xs, 1)
        
        subset = self._parse_subset(subset)

        if SUBSET2DIRECTION[subset] == Direction.FORWARD:
            yxs = torch.hstack((ys, xs))
        else:
            yxs = torch.hstack((xs, ys))
        
        # Evaluate marginal RT
        neglogfys = self.eval_potential(ys, subset, num_layers)
        neglogfyxs = self.eval_potential(yxs, subset, num_layers)

        neglogfxs = neglogfyxs - neglogfys
        return neglogfxs

    def jac_rt(
        self, 
        xs: Tensor, 
        subset: str | None = None,
        num_layers: int | None = None 
    ) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the Jacobian of the deep Rosenblatt transport.

        Evaluates the Jacobian of the mapping $R = \mathcal{R}(X)$, 
        where $R$ denotes the reference random variable, $X$ denotes 
        the approximation to the target random variable, and 
        $\mathcal{R}$ denotes the Rosenblatt transport.

        Note that element $J_{ij}$ of the Jacobian is given by
        $$J_{ij} = \frac{\partial r_{i}}{\partial x_{j}}.$$

        Parameters
        ----------
        xs:
            An $n \times k$ matrix containing a set of samples from the 
            approximation domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers: 
            The number of layers of the deep Rosenblatt transport to 
            evaluate the Jacobian for. If not specified, the Jacobian 
            for the full Rosenblatt transport will be evaluated.

        Returns
        -------
        rs:
            An $n \times k$ matrix containing the corresponding samples 
            after applying the Rosenblatt transport.
        drdxs:
            A $k \times n \times k$ tensor, where element $ijl$ 
            contains element $il$ of the Jacobian for the $j$th sample 
            in `xs`.

        """

        xs = xs.to(**self._factory_kwargs)
        num_xs, dim_xs = xs.shape
        xs_flat = xs.flatten()

        def _eval_rt(xs: Tensor) -> Tuple[Tensor, Tensor]:
            xs = xs.reshape(num_xs, dim_xs)
            rs, _ = self.eval_rt(xs, subset, num_layers)
            rs_summed = rs.sum(dim=0)
            return rs_summed, rs
        
        jac = torch.func.jacrev(_eval_rt, has_aux=True)
        drdxs, rs = jac(xs_flat)
        drdxs = drdxs.reshape(dim_xs, num_xs, dim_xs)
        return rs, drdxs
    
    def jac_irt(
        self, 
        rs: Tensor, 
        subset: str | None = None,
        num_layers: int | None = None 
    ) -> Tuple[Tensor, Tensor]:
        r"""Evaluates the Jacobian of the deep inverse Rosenblatt transport.

        Evaluates the Jacobian of the mapping $X = \mathcal{T}(R)$, 
        where $R$ denotes the reference random variable, $X$ denotes 
        the approximation to the target random variable, and 
        $\mathcal{T}$ denotes the inverse Rosenblatt transport.

        Note that element $J_{ij}$ of the Jacobian is given by
        $$J_{ij} = \frac{\partial x_{i}}{\partial r_{j}}.$$

        Parameters
        ----------
        rs:
            An $n \times k$ matrix containing a set of samples from the 
            reference domain.
        subset: 
            If the samples contain a subset of the variables (*i.e.,* 
            $k < d$), whether they correspond to the first $k$ 
            variables (`subset='first'`) or the last $k$ variables 
            (`subset='last'`). If not specified, `subset='first'` is 
            used.
        num_layers: 
            The number of layers of the deep inverse Rosenblatt 
            transport to evaluate the Jacobian for. If not specified,
            the Jacobian for the full inverse Rosenblatt transport will
            be evaluated.

        Returns
        -------
        xs:
            An $n \times k$ matrix containing the corresponding samples 
            after applying the inverse Rosenblatt transport.
        dxdrs:
            A $k \times n \times k$ tensor, where element $ijl$ 
            contains element $il$ of the Jacobian for the $j$th sample 
            in `rs`.

        """

        rs = rs.to(**self._factory_kwargs)
        num_rs, dim_rs = rs.shape
        rs_flat = rs.flatten()

        def _eval_irt(rs: Tensor) -> Tuple[Tensor, Tensor]:
            rs = rs.reshape(num_rs, dim_rs)
            xs, _ = self.eval_irt(rs, subset, num_layers)
            xs_summed = xs.sum(dim=0)
            return xs_summed, xs
        
        jac = torch.func.jacrev(_eval_irt, has_aux=True)
        dxdrs, xs = jac(rs_flat)
        dxdrs = dxdrs.reshape(dim_rs, num_rs, dim_rs)
        return xs, dxdrs

    def random(self, n: int) -> Tensor: 
        r"""Generates a set of random samples. 

        The samples are distributed according to the DIRT approximation 
        to the target density.
        
        Parameters
        ----------
        n:  
            The number of samples to generate.

        Returns
        -------
        xs:
            An $n \times d$ matrix containing the generated samples.
        
        """
        rs = self.reference.random(n, self.dim, **self._factory_kwargs)
        xs = self.eval_irt(rs)[0]
        return xs
    
    def sobol(self, n: int) -> Tensor:
        r"""Generates a set of QMC samples.

        The samples are distributed according to the DIRT approximation 
        to the target density.
        
        Parameters
        ----------
        n:
            The number of samples to generate.
        
        Returns
        -------
        xs:
            An $n \times d$ matrix containing the generated samples.

        """
        rs = self.reference.sobol(n, self.dim, **self._factory_kwargs)
        xs = self.eval_irt(rs)[0]
        return xs
    

class DIRTMapping(Preconditioner):
    r"""A mapping constructed using another DIRT object.

    Parameters
    ----------
    dirt: 
        A previously constructed DIRT object.
    
    """

    def __init__(self, dirt: DIRT):
        self._dirt = dirt
        self.reference = dirt.reference
        self.dim = dirt.dim
        return

    def Q(self, us: Tensor, subset: str = "first") -> Tuple[Tensor, Tensor]:
        xs, neglogfxs = self._dirt.eval_irt(us, subset)
        neglogrefs = self.reference.eval_potential(us)[0]
        neglogdets = neglogrefs - neglogfxs
        return xs, neglogdets
    
    def Q_inv(self, xs: Tensor, subset: str = "first") -> Tuple[Tensor, Tensor]:
        us, neglogfxs = self._dirt.eval_rt(xs, subset)
        neglogrefs = self.reference.eval_potential(us)[0]
        neglogdets = neglogfxs - neglogrefs
        return us, neglogdets