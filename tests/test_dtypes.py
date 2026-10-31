import unittest
import warnings

import torch
from torch import Tensor

import deep_tensor as dt


BASES = [
    lambda **kwargs: dt.Chebyshev1st(order=10, **kwargs),
    lambda **kwargs: dt.Chebyshev2nd(order=10, **kwargs),
    lambda **kwargs: dt.Fourier(order=5, **kwargs),
    lambda **kwargs: dt.Lagrange1(num_elems=10, **kwargs),
    lambda **kwargs: dt.LagrangeP(order=4, num_elems=3, **kwargs),
    lambda **kwargs: dt.Legendre(order=10, **kwargs),
]


class TestDtypes(unittest.TestCase):

    def test_basis_follows_default_dtype(self):
        """Checks that the dtype of a basis defaults to the PyTorch
        default dtype at the time the basis is constructed.
        """
        default_dtype = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                for basis in BASES:
                    self.assertEqual(basis().dtype, dtype)
        finally:
            torch.set_default_dtype(default_dtype)
        return

    def test_explicit_dtype(self):
        """Checks that a DIRT object constructed using a basis with an
        explicit dtype uses that dtype throughout, regardless of the
        PyTorch default dtype.
        """

        dtype = torch.float32
        self.assertNotEqual(torch.get_default_dtype(), dtype)

        def eval_neglogtarget(xs: Tensor) -> Tensor:
            self.assertEqual(xs.dtype, dtype)
            return 0.5 * xs.square().sum(dim=1)

        for basis in BASES:
            with self.subTest(basis=basis):
                ftt = dt.FTT(basis(dtype=dtype), dt.TT(dt.TTOptions(verbose=0)))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    dirt = dt.DIRT(
                        dt.TargetFunc(eval_neglogtarget),
                        dt.IdentityMapping(dim=2),
                        ftt,
                        options=dt.DIRTOptions(verbose=False)
                    )
                self.assertEqual(dirt.dtype, dtype)
                xs, neglogfxs = dirt.eval_irt(dirt.reference.random(100, 2))
                self.assertEqual(xs.dtype, dtype)
                self.assertEqual(neglogfxs.dtype, dtype)
                self.assertEqual(dirt.random(10).dtype, dtype)
                self.assertEqual(dirt.sobol(10).dtype, dtype)

        return

    def test_low_precision_warning(self):
        """Checks that a warning is raised when a DIRT object is
        constructed with less than double precision.
        """
        basis = dt.Lagrange1(num_elems=10, dtype=torch.float32)
        ftt = dt.FTT(basis, dt.TT(dt.TTOptions(verbose=0)))
        with self.assertWarnsRegex(UserWarning, "double precision"):
            dt.DIRT(
                dt.TargetFunc(lambda xs: 0.5 * xs.square().sum(dim=1)),
                dt.IdentityMapping(dim=2),
                ftt,
                options=dt.DIRTOptions(verbose=False)
            )
        return

    def test_invalid_dtype(self):
        with self.assertRaises(TypeError):
            dt.Lagrange1(num_elems=10, dtype=torch.int64)
        return


if __name__ == "__main__":
    unittest.main()
