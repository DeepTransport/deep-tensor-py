<h1 align="center"> deep-tensor-py </h1>

<div align="center">

[![Unit tests](https://github.com/alexgdebeer/deep-tensor-py/actions/workflows/run_tests.yaml/badge.svg)](https://github.com/alexgdebeer/deep-tensor-py/actions/workflows/run_tests.yaml)
[![Docs build](https://github.com/DeepTransport/deep-tensor-py/actions/workflows/publish_docs.yaml/badge.svg)](https://github.com/DeepTransport/deep-tensor-py/actions/workflows/publish_docs.yaml)
[![PyPI version](https://badge.fury.io/py/deep-tensor-py.svg)](https://badge.fury.io/py/deep-tensor-py)

</div>

This package contains a [PyTorch](https://pytorch.org) implementation of the deep inverse Rosenblatt transport (DIRT) algorithm introduced by Cui and Dolgov [[1](#1)].

## Installation

To install the package, use pip:

```{python}
pip install deep-tensor-py
```

The package can then be imported using

```{python}
import deep_tensor as dt
```

# Datatypes and Devices

$\texttt{deep\_tensor}$ follows the PyTorch conventions for choosing the `dtype` and `device` of tensors. 

The `dtype` and `device` of a DIRT approximation can be set when initialising the polynomial basis used to construct it. For example:

```{python}

basis = dt.Lagrange1(num_elems=30, dtype=torch.float64, device="cpu")

```

Alternatively, this information can be set globally. For example:

```{python}

torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

```

## Examples and Documentation

The following code snippet, from the package paper (*link to be added shortly*) provides a self-contained example in which `deep_tensor` is used to approximate and sample from a two-dimensional distribution.

```{python}

import torch
import deep_tensor as dt

# Specify device and datatype to use
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64

def eval_neglogfx(xs: torch.Tensor) -> torch.Tensor:
    """Evaluates the negative logarithm of the (unnormalised) target density."""
    return (1/2) * (xs[:, 0]**2 + xs[:, 1]**2) + (1/0.08) * (xs[:, 1] - xs[:, 0]**2 + 2.0)**2

target_func = dt.TargetFunc(eval_neglogfx)

# Define a reference density and preconditioning mapping. The target density can be expressed 
# as the product of the unit normal density and an additional function, so an identity mapping
# is appropriate here.
reference = dt.GaussianReference()
preconditioner = dt.IdentityMapping(dim=2, reference=reference)

# Define the type of basis function to use
basis = dt.Fourier(order=20, device=device, dtype=dtype)

# Define a functional tensor train constructor
tt_options = dt.TTOptions(tt_method="amen", max_als=2, init_rank=8)
tt = dt.TT(tt_options)
ftt = dt.FTT(basis, tt)

# Specify the bridging densities
betas = torch.logspace(-1.5, 0.0, 4)
bridge = dt.Tempering(betas)

# Compute and store the DIRT mapping
dirt = dt.DIRT(target_func, preconditioner, ftt, bridge)

# Generate samples from the DIRT density
rs = reference.random(n=1000, d=dirt.dim)
xs, neglogfxs_dirt = dirt.eval_irt(rs)

# Evaluate the target density at each sample and compute the importance weights
neglogfxs_true = eval_neglogfx(xs)
res = dt.run_importance_sampling(neglogfxs_dirt, neglogfxs_true)

```

Additional examples and documentation are available on the package [website](https://deeptransport.github.io/deep-tensor-py/).

## References

[<a id="1">1</a>] 
Cui, T and Dolgov, S (2022). 
*[Deep composition of tensor-trains using squared inverse Rosenblatt transports](https://doi.org/10.1007/s10208-021-09537-5).* 
Foundations of Computational Mathematics **22**, 1863–1922.
