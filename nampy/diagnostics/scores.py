"""Proper scoring rules for row-aligned scalar predictive distributions."""

from __future__ import annotations

import numpy as np
from scipy.integrate import cubature
from scipy.special import beta, ndtr

from ..distributions import (
    AtomMixtureLaw,
    BCCGLaw,
    BCPELaw,
    BCTLaw,
    BetaBinomialLaw,
    DistributionPrediction,
    NegativeBinomialLaw,
    NormalLaw,
    StudentTLaw,
    TruncatedLaw,
)
from ..distributions.observations import log_interval_mass
from .distribution import _vector

_SCORES = ("log", "crps", "quantile", "interval")
# Binary-exact, with room for representable upper-tail probabilities.
_TAIL = 2.0**-49
_RTOL = 1e-8


def _score_options(scores, tau, alpha):
    names = (scores,) if isinstance(scores, str) else tuple(scores)
    if len(set(names)) != len(names) or any(s not in _SCORES for s in names):
        raise ValueError(f"scores must contain distinct names from {_SCORES}.")
    for name, value in (("tau", tau), ("alpha", alpha)):
        if not np.isscalar(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be a probability strictly inside (0, 1).")
    if "interval" in names and (alpha / 2 == 0 or 1 - alpha / 2 == 1):
        raise ValueError("alpha gives interval probabilities outside float precision.")
    return names


def _first_absolute_bound(row, y, lower, upper):
    """Bound E|X-y| for the omitted tails, or return None for divergent E|X|."""
    if np.isfinite(lower) and np.isfinite(upper):
        return max(abs(lower - y), abs(upper - y))
    law = row.law
    if isinstance(law, AtomMixtureLaw):
        mass = np.array([row.parameters[name][0] for name in law.mass_names])
        continuous = (
            1 - mass.sum()
            if law.continuous_mass_name is None
            else row.parameters[law.continuous_mass_name][0]
        )
        bound = mass @ np.abs(np.asarray(law.atoms) - y)
        if continuous == 0:
            return bound
        base = _base_prediction(row)
        lo, hi = base.quantile([0, 1])[0]
        component = _first_absolute_bound(base, y, lo, hi)
        return None if component is None else bound + continuous * component
    if isinstance(law, TruncatedLaw) and "mean" not in row.spec.operations:
        base = _base_prediction(row)
        lo, hi = base.quantile([0, 1])[0]
        bound = _first_absolute_bound(base, y, lo, hi)
        log_mass = log_interval_mass(
            base.law,
            base.parameters,
            base.context,
            np.array([[law.lower]]),
            np.array([[law.upper]]),
        ).item()
        if bound is None:
            return None
        with np.errstate(over="ignore", divide="ignore"):
            bound /= np.exp(log_mass)
        if not np.isfinite(bound):
            raise ArithmeticError("Truncated CRPS tail bound exceeds float precision.")
        return bound
    mean = row.mean().item()
    if not np.isfinite(mean):
        # These families explicitly report an undefined moment. Other laws
        # may simply overflow (e.g. lognormal with a large log-scale).
        if isinstance(law, StudentTLaw) and row.parameters["df"][0] <= 1:
            return None
        if isinstance(law, (BCCGLaw, BCTLaw, BCPELaw)):
            nu = row.parameters["nu"][0]
            if -1 <= nu < 0:
                return None
            if isinstance(law, BCTLaw) and (
                nu == 0 or nu > 0 and 1 / nu >= row.parameters["tau"][0]
            ):
                return None
            if isinstance(law, BCPELaw) and nu == 0:
                tau = row.parameters["tau"][0]
                if tau < 1 or tau == 1 and row.parameters["sigma"][0] >= np.sqrt(2):
                    return None
        raise ArithmeticError("CRPS requires a representable first moment.")
    if np.isfinite(lower):
        return mean - lower + abs(y - lower)
    if np.isfinite(upper):
        return upper - mean + abs(y - upper)
    # t tails can have a first absolute moment without a variance.
    if isinstance(law, StudentTLaw) and row.parameters["df"][0] <= 2:
        df = row.parameters["df"][0]
        # E|T_df| = 2 sqrt(df) / ((df-1) B(1/2, df/2)).
        spread = 2 * np.sqrt(df) / ((df - 1) * beta(0.5, df / 2))
        return abs(mean - y) + row.parameters["scale"][0] * spread
    return abs(mean - y) + np.sqrt(row.variance().item())


def _base_prediction(row):
    base = row.law.base
    return DistributionPrediction(
        base,
        {name: row.parameters[name] for name in base.spec.parameter_names},
        context=row.context,
    )


def _count_crps(row, y):
    """Integrate constant CDF steps and bound the unvisited count tail."""
    if isinstance(row.law, BetaBinomialLaw):
        stop = int(row.context["trials"][0])
        if stop > 100_000:
            raise ArithmeticError(
                "Count CRPS exceeds the supported 100000-step budget."
            )
        k = np.arange(stop + 1)
        pars = {name: np.broadcast_to(v, k.shape) for name, v in row.parameters.items()}
        ctx = {"trials": np.full_like(k, stop)}
        mass = np.exp(row.law.evaluate("log_prob", pars, context=ctx, values=k))
        if abs(mass.sum() - 1) > 1e-10 or not np.isfinite(mass).all():
            raise ArithmeticError("Beta-binomial mass does not sum to one accurately.")
        cdf = np.cumsum(mass)[:-1]
        sf = np.cumsum(mass[:0:-1])[::-1]
        left = np.clip(y - k[:-1], 0, 1)
        return (
            np.sum(left * cdf**2 + (1 - left) * sf**2) + max(-y, 0) + max(y - stop, 0)
        )
    lower, upper = row.quantile([0, 1 - 1e-12])[0]
    mean = row.mean().item()
    if lower != 0 or not np.isfinite(upper) or upper > 100_000:
        raise ArithmeticError("Count CRPS exceeds the supported 100000-step budget.")
    stop = int(upper)
    while stop <= 100_000:
        k = np.arange(stop, dtype=float)
        pars = {name: np.broadcast_to(v, k.shape) for name, v in row.parameters.items()}
        ctx = {name: np.broadcast_to(v, k.shape) for name, v in row.context.items()}
        # Split [k,k+1) at y, including when a continuous observation is
        # scored against a discrete forecast.
        left = np.clip(y - k, 0, 1)
        cdf = row.law.evaluate("cdf", pars, context=ctx, values=k)
        sf = row.law.evaluate("survival", pars, context=ctx, values=k)
        value = np.sum(left * cdf**2 + (1 - left) * sf**2)
        value += max(-y, 0) + max(y - stop, 0)
        # Beyond stop: integral of S^2 <= S(stop) E[X]. Up to y replacing
        # F^2 by 1 incurs at most 2 S(stop) per unit length.
        error = row.survival(stop).item() * (mean + 2 * max(y - stop, 0))
        if error <= _RTOL * value:
            return value
        stop = 2 * stop + 1
    raise ArithmeticError("Count CRPS tail bound exceeds the requested tolerance.")


def _discrete_pinball_integral(row, y, qlo):
    """Integrate the constant quantile plateaus on the retained probabilities."""
    left = _TAIL
    atom = qlo
    total = 0.0
    for _ in range(10000):
        right = min(row.cdf(atom).item(), 1 - _TAIL)
        if not np.isfinite(right) or right < left:
            raise ArithmeticError("Discrete CDF and quantile operations disagree.")
        # Integrate the linear probability weight exactly on each plateau.
        weight = (1 - left) + (1 - right) if atom > y else left + right
        total += abs(atom - y) * (right - left) * weight
        if right == 1 - _TAIL:
            return total
        following = row.quantile(np.nextafter(right, 1.0)).item()
        if not following > atom:
            raise ArithmeticError("Discrete quantile jump cannot be resolved.")
        left, atom = right, following
    raise ArithmeticError("Discrete CRPS exceeds the 10000-atom enumeration budget.")


def _quantile_crps(row, y):
    lower, qlo, qhi, upper = row.quantile([0, _TAIL, 1 - _TAIL, 1])[0]
    bound = _first_absolute_bound(row, y, lower, upper)
    if bound is None:
        return np.inf
    if lower == upper:
        return abs(lower - y)
    if not np.isfinite([qlo, qhi, bound]).all():
        raise ArithmeticError("CRPS quantiles or moment bound exceed float precision.")
    if row.spec.response_kind == "discrete":
        value = _discrete_pinball_integral(row, y, qlo)
        error = 0
    else:
        value, error = _continuous_pinball_integral(row, y)
    # At p < eps, the contribution is bounded by p|y-Q| for Q<=y
    # and by (Q(eps)-y)_+ otherwise. Apply the symmetric upper-tail bound.
    omitted = 2 * _TAIL * (bound + max(qlo - y, 0) + max(y - qhi, 0))
    # Near a large location a float quantile may lose the whole spread.
    # E|Q| <= E|Q-y| + |y| bounds the scale of quantile rounding.
    rounding = 2 * np.finfo(float).eps * (bound + abs(y))
    if not np.isfinite(value) or omitted + rounding + error > _RTOL * value:
        raise ArithmeticError(
            f"{row.spec.name} CRPS could not resolve the quantile integral "
            "to relative tolerance 1e-8."
        )
    return value


def _continuous_pinball_integral(row, y):
    splits = [row.cdf(y).item()]
    for atom in row.spec.atom_locations or ():
        splits.extend([row.cdf_left(atom).item(), row.cdf(atom).item()])
    if not np.all(np.isfinite(splits)):
        raise ArithmeticError("CRPS requires finite CDF values.")
    # On each half use t = min(p, 1-p), integrate in log(t). Splitting at
    # F(y) and the ends of every atom's plateau keeps pinball kinks out of
    # the quadrature panels. The t factor below is the log-scale Jacobian.
    starts, widths, upper_half = [], [], []
    for high in (False, True):
        knots = 1 - np.asarray(splits) if high else np.asarray(splits)
        knots = np.unique(np.clip([_TAIL, *knots, 0.5], _TAIL, 0.5))
        log_knots = np.log(knots)
        starts.extend(log_knots[:-1])
        widths.extend(np.diff(log_knots))
        upper_half.extend([high] * (len(knots) - 1))
    starts, widths, upper_half = map(np.asarray, (starts, widths, upper_half))

    def integrand(x):
        tail = np.exp(starts + x * widths)
        probs = np.where(upper_half, 1 - tail, tail)
        q = row.quantile(probs.ravel())[0].reshape(probs.shape)
        # Keep the complement directly: 1 - (1 - tail) loses precision.
        complement = np.where(upper_half, tail, 1 - tail)
        loss = _pinball(y, q, probs, complement)
        return 2 * np.sum(loss * tail * widths, axis=1)

    result = cubature(integrand, [0.0], [1.0], rtol=2e-10, max_subdivisions=256)
    if result.status != "converged":
        raise ArithmeticError(f"{row.spec.name} CRPS quadrature did not converge.")
    return float(result.estimate), float(result.error)


def _pinball(y, q, probability, complement):
    weight = np.where(y < q, complement, probability)
    # Subtract first for nearby outcomes. Opposite signs can overflow the
    # difference even when the probability-weighted loss fits in a float.
    with np.errstate(over="ignore"):
        delta = q - y
        return np.where(
            np.isinf(delta), np.abs(weight * q - weight * y), weight * np.abs(delta)
        )


def _crps(distribution, y):
    if type(distribution.law) is NormalLaw:
        loc = distribution.parameters["loc"]
        sd = distribution.parameters["scale"]
        with np.errstate(over="ignore", invalid="ignore"):
            delta = y - loc
            z = delta / sd
            # Scale first only where the response difference overflows.
            wide = np.isinf(delta)
            z[wide] = y[wide] / sd[wide] - loc[wide] / sd[wide]
            tilt = 2 * ndtr(z) - 1
            spread = np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi)
            values = delta * tilt + sd * spread
            values[wide] = sd[wide] * (z[wide] * tilt[wide] + spread[wide])
            return values
    required = {"quantile", "cdf"}
    if distribution.spec.response_kind == "mixed":
        required.add("cdf_left")
        if distribution.spec.atom_locations is None:
            raise NotImplementedError(
                "Mixed-law CRPS requires declared atom locations."
            )
    counts = isinstance(distribution.law, (NegativeBinomialLaw, BetaBinomialLaw))
    if isinstance(distribution.law, BetaBinomialLaw):
        required = {"log_prob"}
    elif counts:
        required.update(["mean", "survival"])
    missing = required.difference(distribution.spec.operations)
    if missing:
        raise NotImplementedError(
            f"{distribution.spec.name} CRPS requires {sorted(missing)}."
        )
    values = np.empty(len(y))
    for i in range(len(y)):
        row = DistributionPrediction(
            distribution.law,
            {k: v[i : i + 1] for k, v in distribution.parameters.items()},
            context={k: v[i : i + 1] for k, v in distribution.context.items()},
        )
        values[i] = _count_crps(row, y[i]) if counts else _quantile_crps(row, y[i])
    return values


def proper_scores(distribution, y, *, scores=_SCORES, tau=0.5, alpha=0.1):
    """Compute negatively oriented proper scores on aligned prediction rows.

    Parameters
    ----------
    distribution : DistributionPrediction
        Scalar conditional distributions for the held-out rows.
    y : array-like of shape (n,)
        Finite observations. NaN observations and missing predictions give NaN.
    scores : str or sequence of str, optional
        Select any of ``log``, ``crps``, ``quantile``, and ``interval`` (default: all).
    tau : float, default=0.5
        Probability strictly inside (0, 1) for the pinball loss.
    alpha : float, default=0.1
        Miscoverage probability for the central predictive interval.

    Returns
    -------
    dict of str to ndarray
        Read-only score vectors. Smaller values favor the forecast. A nonfinite
        score on an observed row gives positive infinity.

    Notes
    -----
    Log score is minus log density or mass. Pinball loss weights overprediction
    by 1-tau and underprediction by tau. Interval score adds 2/alpha times
    the distance outside the central interval to its width.

    CRPS uses the finite-first-absolute-moment domain of the energy formula.
    A law reporting an undefined first moment (e.g., Student-t with df <= 1)
    receives positive infinity. Normal CRPS uses its exact Gaussian expression.
    Supplied count laws integrate CDF steps (up to 100,000). Other discrete
    laws enumerate up to 10,000 quantile plateaus. For continuous and mixed
    laws, CRPS integrates twice the pinball loss in probability space.
    Estimated quadrature error, a first-moment bound on omitted tails and a
    quantile rounding allowance must together be within 1e-8 relative to
    the score, otherwise an ArithmeticError is raised. Declared atoms provide
    quadrature breakpoints.
    Unbounded laws need a first absolute moment bound, obtained from their
    support, moments, or the supplied Student-t parameterization.

    References
    ----------
    Matheson and Winkler (1976), Scoring Rules for Continuous Probability
    Distributions. Gneiting and Raftery (2007), Strictly Proper Scoring Rules,
    Prediction, and Estimation. Jordan, Krüger and Lerch (2019), Evaluating
    Probabilistic Forecasts with scoringRules.
    """
    names = _score_options(scores, tau, alpha)
    y = _vector(y, distribution.n_rows, "y")
    if np.isinf(y).any():
        raise ValueError("Observed y must be finite or NaN.")
    valid = np.isfinite(y) & np.isfinite(
        distribution.parameters[distribution.spec.parameter_names[0]]
    )
    if not np.all(valid):
        distribution = DistributionPrediction(
            distribution.law,
            {k: v[valid] for k, v in distribution.parameters.items()},
            context={k: v[valid] for k, v in distribution.context.items()},
        )
        y = y[valid]
    result = {}
    for name in names:
        if name == "log":
            value = -distribution.log_prob(y)
        elif name == "crps":
            value = _crps(distribution, y)
        elif name == "quantile":
            q = distribution.quantile(tau)[:, 0]
            value = _pinball(y, q, tau, 1 - tau)
        else:
            lo, hi = distribution.quantile([alpha / 2, 1 - alpha / 2]).T
            distance = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
            value = (hi - lo) + 2 * distance / alpha
        aligned = np.full(valid.shape, np.nan)
        aligned[valid] = np.where(np.isfinite(value), value, np.inf)
        aligned.setflags(write=False)
        result[name] = aligned
    return result
