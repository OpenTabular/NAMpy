"""Fixed-smoothing Cox convergence when objective differences round to zero."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from nampy import CoxGAM
from nampy.gam.fit.solvers.cox import _refine_precision_loss
from nampy.survival import SurvivalTarget


def _sample(seed):
    rng = np.random.default_rng(1000 + seed)
    data = pd.DataFrame({"x": rng.uniform(0, 1, 96), "z": rng.uniform(0, 1, 96)})
    hazard = np.exp(0.8 * np.sin(3 * data.x) + 0.5 * data.z)
    time = rng.exponential(1 / hazard)
    censor = rng.exponential(2.0, len(data))
    return data, SurvivalTarget(np.minimum(time, censor), time <= censor)


@pytest.mark.parametrize("formula", ["~x+z", "~s(x,k=6)+z"])
@pytest.mark.parametrize("seed", [2, 11, 17, 23, 27, 28])
def test_fixed_cox_roundoff_fits_match_tighter_solution(formula, seed):
    data, target = _sample(seed)
    fitted = CoxGAM(formula=formula).fit(data, target)
    tighter = CoxGAM(formula=formula, tol=1e-12).fit(data, target)
    assert_allclose(fitted.predict_link(data), tighter.predict_link(data), atol=2e-7)


def test_precision_refinement_uses_gradient_when_objective_is_flat():
    optimum = np.array([0.3, -0.7])
    curvature = np.diag([2.0, 5.0])

    def objective(beta):
        delta = beta - optimum
        return 1e20 + 0.5 * delta @ curvature @ delta, curvature @ delta

    beta, iterations = _refine_precision_loss(
        objective, lambda beta: curvature, optimum + 1e-5, tol=1e-9, max_iter=5
    )
    assert_allclose(beta, optimum, atol=1e-15)
    assert iterations == 2


@pytest.mark.parametrize("curvature", [np.zeros((2, 2)), -np.eye(2), np.full((2, 2), np.nan)])
def test_precision_refinement_rejects_invalid_curvature(curvature):
    assert _refine_precision_loss(
        lambda beta: (1.0, np.ones(2)), lambda beta: curvature,
        np.zeros(2), tol=1e-9, max_iter=5,
    ) is None


def test_precision_refinement_rejects_nonimproving_gradient():
    assert _refine_precision_loss(
        lambda beta: (1.0, np.ones(2)), lambda beta: np.eye(2),
        np.zeros(2), tol=1e-9, max_iter=5,
    ) is None


def test_fixed_cox_iteration_limit_still_raises():
    data, target = _sample(2)
    with pytest.raises(RuntimeError, match="failed"):
        CoxGAM(formula="~x+z", max_iter=1).fit(data, target)
