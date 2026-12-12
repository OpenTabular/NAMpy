"""Proper scoring rules for row-aligned scalar predictive distributions."""

from __future__ import annotations

import numpy as np
from scipy.integrate import cubature
from scipy.special import beta, gammainc, ndtr, poch

from ..distributions import (
    AtomMixtureLaw,
    BetaBinomialLaw,
    DistributionPrediction,
    GammaLaw,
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
    """Bound E|X-y| for the omitted tails when a finite bound is available."""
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
        return bound + continuous * component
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
        with np.errstate(over="ignore", divide="ignore"):
            bound /= np.exp(log_mass)
        if not np.isfinite(bound):
            raise ArithmeticError("Truncated CRPS tail bound exceeds float precision.")
        return bound
    mean = row.mean().item()
    if not np.isfinite(mean):
        raise ArithmeticError("no finite first-moment bound for the omitted tails")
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
    # Student-t tails decay as x**(-df). Their squared integral diverges
    # precisely when 2*df <= 1, independently of the observation.
    if type(row.law) is StudentTLaw and row.parameters["df"][0] <= 0.5:
        return np.inf
    lower, qlo, qhi, upper = row.quantile([0, _TAIL, 1 - _TAIL, 1])[0]
    bound = _first_absolute_bound(row, y, lower, upper)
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


def _cauchy_crps(loc, scale, y):
    """Integrate the squared Cauchy CDF on the response scale."""
    # The standard score at zero is 2 log(2)/pi. Its derivative at z is
    # 2 F(z) - 1 = 2 atan(z)/pi, so the increment is proportional to
    # z atan(z) - log(hypot(1,z)). Rescale before forming a large ratio.
    from scipy.special import xlogy

    with np.errstate(over="ignore", under="ignore"):
        distance = np.abs(y - loc)
        wide = np.isinf(distance)
        distance = np.where(wide, np.abs(0.5 * y - 0.5 * loc), distance)
        sd = np.where(wide, 0.5 * scale, scale)
        unit = np.maximum(distance, sd)
        x, s = distance / unit, sd / unit
        value = (
            (2 / np.pi)
            * (
                x * np.arctan2(x, s)
                + s * (np.log(2.0) - np.log(np.hypot(s, x)))
                + xlogy(s, s)
            )
            * unit
        )
        return np.where(wide, value * 2, value)


def _score_potential(law, parameters, t):
    """Potential with derivative 2F(t)-1 and its numerical error scale."""
    if type(law) is StudentTLaw:
        # Cauchy E|X-t| is infinite, but its CRPS is a finite potential with
        # derivative 2F(t)-1. Only its differences enter mixture cross terms.
        value = _cauchy_crps(parameters["loc"], parameters["scale"], t)
        return value, value
    if type(law) is GammaLaw:
        shape, rate = parameters["shape"], parameters["rate"]
        mean = shape / rate
        if np.isscalar(t) and t <= 0:
            return mean - t, mean - t
        x = rate * np.maximum(t, 0)
        # E[X 1(X <= t)] = mean * F_{shape+1,rate}(t).
        deviation = t * (2 * gammainc(shape, x) - 1) - mean * (
            2 * gammainc(shape + 1, x) - 1
        )
        return deviation, abs(t) + mean
    sd = parameters["scale"]
    delta = t - parameters["loc"]
    z = delta / sd
    deviation = delta * (2 * ndtr(z) - 1) + sd * np.sqrt(2 / np.pi) * np.exp(
        -(z**2) / 2
    )
    return deviation, abs(delta) + sd


def _closed_crps(law, parameters, y):
    """Evaluate scalar closed forms and pairwise cross terms for fixed atoms."""
    mixed = type(law) is AtomMixtureLaw
    base = law.base if mixed else law
    deviation, y_scale = _score_potential(base, parameters, y)
    if type(base) is GammaLaw:
        # Half E|X-X'| = 1 / (rate * B(1/2, shape)).
        shape = parameters["shape"]
        ratio = poch(shape, 0.5)
        # Subtracting two large log-gammas degrades the ratio near 1e4.
        # In this range Stirling's expansion has omitted O(shape**-4) terms.
        large = shape > 1000
        inv = 1 / shape[large]
        ratio[large] = np.sqrt(shape[large]) * (
            1 + inv * (-1 / 8 + inv * (1 / 128 + inv * (5 / 1024)))
        )
        half_pair = ratio / np.sqrt(np.pi) / parameters["rate"]
    elif type(base) is NormalLaw:
        half_pair = parameters["scale"] / np.sqrt(np.pi)
    else:
        half_pair = 0.0  # The Cauchy potential is already the base CRPS.
    values = deviation - half_pair
    scale = y_scale + half_pair
    if mixed:
        masses, continuous = law._weights(parameters)
        # Expand the squared CDF residual of the mixture into component pairs.
        # A base/atom cross integral is the integral of F from atom to y
        # (atom < y) or of 1-F from y to atom. As the potential derivative
        # is 2F-1, twice that integral is D(y)-D(atom)+|y-atom|.
        # When y equals an atom the cross term vanishes exactly. This keeps
        # the continuous^2 contribution even for an almost pure point mass.
        values = np.where(continuous > 0, continuous * (continuous * values), 0)
        scale = np.where(continuous > 0, continuous * (continuous * scale), 0)
        for j, atom in enumerate(law.atoms):
            p = masses[:, j]
            distance = abs(y - atom)
            values += np.where(p > 0, p * (p * distance), 0)
            atom_deviation, atom_scale = _score_potential(base, parameters, atom)
            cross = (deviation - atom_deviation) + distance
            active = (continuous > 0) & (p > 0) & (atom != y)
            values += np.where(active, continuous * (p * cross), 0)
            # The error scale includes both operands of the cross-term subtraction.
            scale += np.where(
                active, continuous * (p * (y_scale + atom_scale + distance)), 0
            )
            for k in range(j):
                # The point-point cross term is twice the overlap of the
                # segments from y to each atom on the same side of y.
                other = law.atoms[k]
                overlap = np.maximum(np.maximum(other - y, y - atom), 0)
                values += 2 * p * (masses[:, k] * overlap)
    # Re-evaluate cancellation-prone rows through the independent quadrature.
    # The allowance is absolute before comparing it with the size of the score.
    bad = (
        ~np.isfinite(values)
        | ~np.isfinite(scale)
        | (32 * np.finfo(float).eps * scale > 1e-10 * values)
    )
    if type(base) is StudentTLaw:
        bad |= parameters["df"] != 1
    return values, np.flatnonzero(bad)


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
            if not np.isfinite(values).all():
                count = np.count_nonzero(~np.isfinite(values))
                raise ArithmeticError(
                    f"Normal CRPS exceeds float precision on {count} row(s)."
                )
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
    law = distribution.law
    base = law.base if type(law) is AtomMixtureLaw else law
    if type(base) in (NormalLaw, GammaLaw) or (
        type(base) is StudentTLaw and np.any(distribution.parameters["df"] == 1)
    ):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values, pending = _closed_crps(law, distribution.parameters, y)
    else:
        values, pending = np.empty(len(y)), range(len(y))
    errors = {}
    for i in pending:
        row = DistributionPrediction(
            distribution.law,
            {k: v[i : i + 1] for k, v in distribution.parameters.items()},
            context={k: v[i : i + 1] for k, v in distribution.context.items()},
        )
        try:
            values[i] = _count_crps(row, y[i]) if counts else _quantile_crps(row, y[i])
        except ArithmeticError as error:
            reason = str(error)
            errors[reason] = errors.get(reason, 0) + 1
    if errors:
        count = sum(errors.values())
        details = "; ".join(f"{reason} ({n})" for reason, n in errors.items())
        raise ArithmeticError(
            f"crps unavailable on {count} observed row(s): {details}."
        )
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
        Read-only score vectors. Smaller values favor the forecast. Infinite
        losses retain their signs, including minus infinity at a density pole.

    Raises
    ------
    ValueError
        If a score evaluates to NaN on observed rows with valid predictions.
        The error identifies the score and the number of such rows.
    ArithmeticError
        If a numerical CRPS cannot be resolved with a valid tail bound.

    Notes
    -----
    Log score is minus log density or mass. Pinball loss weights overprediction
    by 1-tau and underprediction by tau. Interval score adds 2/alpha times
    the distance outside the central interval to its width.

    The defining integral for CRPS uses the squared difference between the
    predictive CDF and the observation's step function. For Student-t laws it
    diverges for df <= 1/2 (positive infinity). For 1/2 < df < 1 it is finite
    but unavailable here because the numerical method needs a tail bound.
    Normal, Gamma, Cauchy and fixed-atom mixtures of these bases have analytic
    scores. Supplied count laws integrate at most 100,000 CDF steps. Exceeding
    that budget on any row makes the requested CRPS vector unavailable. Other
    discrete laws enumerate up to 10,000 quantile plateaus. The numerical
    fallback integrates twice the pinball loss in probability space.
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
    Probabilistic Forecasts with scoringRules. Scheuerer and Möller (2015),
    Probabilistic wind speed forecasting on a grid based on ensemble model
    output statistics.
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
        undefined = np.count_nonzero(np.isnan(value))
        if undefined:
            raise ValueError(f"{name} score is NaN on {undefined} observed row(s).")
        aligned[valid] = value
        aligned.setflags(write=False)
        result[name] = aligned
    return result
