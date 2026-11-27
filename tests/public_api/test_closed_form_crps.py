"""Gamma and atom-mixture energy formulas against separate CRPS integrals."""

import mpmath as mp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import gammainc, gammaincc

from nampy.diagnostics import proper_scores
from nampy.diagnostics.scores import _quantile_crps
from nampy.distributions import (
    AtomMixtureLaw,
    DistributionPrediction,
    GammaLaw,
    NormalLaw,
)


@pytest.mark.parametrize("kind", ["gamma", "gamma_atoms", "normal_atoms"])
def test_vectorized_crps_agrees_with_quantile_quadrature(kind):
    rng = np.random.default_rng(45)
    n = 18
    y = rng.uniform(-1, 4, n)
    y[:4] = [0, -0.4, 1.5, 0]
    if kind == "normal_atoms":
        law = NormalLaw()
        parameters = {"loc": rng.normal(size=n), "scale": np.exp(rng.uniform(-2, 2, n))}
    else:
        law = GammaLaw()
        shape = np.exp(rng.uniform(-2.5, 4, n))
        shape[:5] = [0.01, 0.5, 1000, 0.01, 8832.9]
        rate = shape / np.exp(rng.uniform(-1.2, 1.2, n))
        y[4] = shape[4] / rate[4]
        parameters = {"shape": shape, "rate": rate}
    if kind.endswith("atoms"):
        law = AtomMixtureLaw(law, (0.0, 1.5), ("p0", "p1"), continuous_mass_name="pc")
        masses = rng.dirichlet([1.5, 1, 2], size=n)
        masses[3] = [1, 0, 0]
        parameters.update(zip(("p0", "p1", "pc"), masses.T, strict=True))
    values = proper_scores(DistributionPrediction(law, parameters), y, scores="crps")[
        "crps"
    ]
    reference = []
    for i, observation in enumerate(y):
        row = DistributionPrediction(
            law, {k: v[i : i + 1] for k, v in parameters.items()}
        )
        reference.append(_quantile_crps(row, observation))
    assert_allclose(values, reference, rtol=1e-10, atol=0)


def test_zero_adjusted_gamma_against_direct_cdf_integral():
    # Integrate the square of F below y and the square of the survival above y
    # independently, splitting at the atom. No quantiles or energy formula.
    law = AtomMixtureLaw(GammaLaw(), (0.0,), ("p0",))
    y = np.array([0.0, -1.0, 1.3, 5.1])
    a = np.array([0.5, 1.5, 2.0, 15.0])
    b = np.array([0.5, 0.1, 1.7, 2.2])
    p = np.array([0.4, 0.7, 0.1, 0.2])
    prediction = DistributionPrediction(law, {"shape": a, "rate": b, "p0": p})

    def from_cdf(yi, ai, bi, pi):
        cut = max(0.0, yi)
        left = quad(lambda t: (pi + (1 - pi) * gammainc(ai, bi * t)) ** 2, 0, cut)[0]
        right = quad(lambda t: ((1 - pi) * gammaincc(ai, bi * t)) ** 2, cut, np.inf)[0]
        return max(-yi, 0) + left + right

    reference = [from_cdf(*row) for row in zip(y, a, b, p, strict=True)]
    assert_allclose(
        proper_scores(prediction, y, scores="crps")["crps"], reference, rtol=1e-10
    )


def test_gamma_cancellation_at_zero_uses_accurate_fallback():
    # At y=0 both terms of the energy identity approach the mean as shape -> 0.
    shape = 1e-5
    d = DistributionPrediction(GammaLaw(), {"shape": [shape], "rate": [1.0]})
    with mp.workdps(50):
        reference = float(mp.mpf(shape) - 1 / mp.beta(0.5, shape))
    assert_allclose(proper_scores(d, [0], scores="crps")["crps"], reference, rtol=1e-10)


def test_gamma_atom_retains_tiny_explicit_continuous_mass():
    # F differs from the point mass only through its survival above zero.
    law = AtomMixtureLaw(GammaLaw(), (0.0,), ("p0",), continuous_mass_name="pc")
    pc = 1e-18
    d = DistributionPrediction(
        law, {"shape": [1.0], "rate": [3.0], "p0": [1.0], "pc": [pc]}
    )
    assert_allclose(
        proper_scores(d, [0], scores="crps")["crps"], [pc**2 / 6], rtol=1e-12, atol=0
    )
