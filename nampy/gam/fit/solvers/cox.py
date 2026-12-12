"""Fixed-penalty Cox coefficient solving; no automatic smoothing fallback."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ...losses.cox import cox_partial_likelihood


@dataclass(frozen=True)
class CoxSolution:
    coefficients: np.ndarray
    covariance: np.ndarray
    partial_log_likelihood: float
    iterations: int


def _refine_precision_loss(objective, hessian, beta, *, tol, max_iter):
    """Resolve Newton steps whose objective decrease is below roundoff.

    Require positive curvature and decreasing gradient norm until the Newton
    correction meets Newton-CG's coefficient-update tolerance. A failed line
    search alone is never evidence of convergence.
    """
    beta = beta.copy()
    for iteration in range(1, max_iter + 1):
        value, gradient = objective(beta)
        curvature = hessian(beta)
        if not (np.isfinite(value) and np.isfinite(gradient).all()
                and np.isfinite(curvature).all()):
            return None
        try:
            np.linalg.cholesky(curvature)
            step = np.linalg.solve(curvature, -gradient)
        except np.linalg.LinAlgError:
            return None
        candidate = beta + step
        if not np.isfinite(candidate).all():
            return None
        candidate_value, candidate_gradient = objective(candidate)
        if not (np.isfinite(candidate_value) and np.isfinite(candidate_gradient).all()):
            return None
        if np.linalg.norm(step, ord=1) <= len(beta) * tol:
            return candidate, iteration
        if np.linalg.norm(candidate_gradient) >= np.linalg.norm(gradient):
            return None
        beta = candidate
    return None


def fit_cox(matrix, penalty, time, event, strata, offset, *, max_iter, tol):
    """Newton-CG with exact risk-set gradient/Hessian in identified coordinates.

    This is a fixed-smoothing solver with validated mgcv endpoints. It does not
    claim mgcv's outer REML iteration or smoothing derivatives. Nonconvergence,
    nonfinite curvature and singularity propagate. Precision-loss exits are
    checked with the same Newton-step tolerance using exact curvature.
    """

    def objective(beta):
        value, gradient, _ = cox_partial_likelihood(
            beta, matrix, time, event, strata, offset
        )
        return -value + 0.5 * beta @ penalty @ beta, -gradient + penalty @ beta

    def hessian(beta):
        return (
            -cox_partial_likelihood(beta, matrix, time, event, strata, offset)[2]
            + penalty
        )

    solved = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        jac=True,
        hess=hessian,
        method="Newton-CG",
        options={"xtol": tol, "maxiter": max_iter},
    )
    if not solved.success and solved.status == 2 and np.isfinite(solved.x).all():
        refined = _refine_precision_loss(
            objective, hessian, solved.x, tol=tol,
            max_iter=max(0, max_iter - int(solved.nit)),
        )
        if refined is not None:
            solved.x, iterations = refined
            solved.fun = objective(solved.x)[0]
            solved.nit += iterations
            solved.success = True
    if not solved.success or not np.isfinite(solved.x).all():
        raise RuntimeError(
            f"Fixed-smoothing Cox coefficient fitting failed: {solved.message}"
        )
    curvature = hessian(solved.x)
    if not np.isfinite(curvature).all() or not np.isfinite(solved.fun):
        raise RuntimeError("Cox coefficient curvature/likelihood is nonfinite.")
    np.linalg.cholesky(curvature)
    covariance = np.linalg.solve(curvature, np.eye(len(solved.x)))
    likelihood = -float(solved.fun) + 0.5 * solved.x @ penalty @ solved.x
    return CoxSolution(solved.x.copy(), covariance, float(likelihood), int(solved.nit))
