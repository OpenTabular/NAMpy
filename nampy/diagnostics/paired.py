"""Paired uncertainty for held-out predictive score differences."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import ndtri


@dataclass(frozen=True)
class PairedScoreDifference:
    """Weighted candidate-minus-reference score difference on held-out rows.

    Parameters
    ----------
    mean : float
        Weighted mean difference. Negative values favor the candidate.
    standard_error : float
        Estimated sampling standard deviation of the weighted mean.
    lower, upper : float
        Endpoints of the two-sided interval.
    level : float
        Nominal coverage probability.
    method : str
        Interval method, one of ``iid``, ``block``, or ``group``.
    n_rows : int
        Number of paired rows with positive weight.
    """

    mean: float
    standard_error: float
    lower: float
    upper: float
    level: float
    method: str
    n_rows: int


def _sum_rows(values):
    """Sum signed contributions accurately even when large values cancel."""
    return np.fromiter((fsum(row) for row in values), dtype=float, count=len(values))


def _bootstrap_means(differences, weights, method, block_length, labels, count, rng):
    weighted = weights * differences
    n = len(weights)
    if method == "group":
        codes, unique = pd.factorize(labels, sort=False)
        if np.any(codes < 0) or len(unique) < 2:
            raise ValueError(
                "groups requires at least two groups and no missing labels."
            )
        order = np.argsort(codes, kind="stable")
        by_group = np.split(weighted[order], np.cumsum(np.bincount(codes))[:-1])
        sums = _sum_rows(by_group)
        masses = np.bincount(codes, weights=weights)
        draws_per_sample = len(unique)
        remainder = 0
    else:
        if not isinstance(block_length, Integral) or not 1 <= block_length < n:
            raise ValueError("block_length must be an integer from 1 to n_rows - 1.")
        draws_per_sample, remainder = divmod(n, block_length)
        windows = np.lib.stride_tricks.sliding_window_view
        score_blocks = windows(weighted, block_length)
        weight_blocks = windows(weights, block_length)
        sums = _sum_rows(score_blocks)
        masses = weight_blocks.sum(axis=1)
        if remainder:
            tail_sums = _sum_rows(score_blocks[:, :remainder])
            tail_masses = weight_blocks[:, :remainder].sum(axis=1)

    means = np.empty(count)
    # Bound memory even when resampling many individual rows or groups.
    batch = max(1, 100_000 // (draws_per_sample + 1))
    for start in range(0, count, batch):
        size = min(batch, count - start)
        indices = rng.integers(len(sums), size=(size, draws_per_sample))
        contributions = sums[indices]
        totals = masses[indices].sum(axis=1)
        if remainder:
            final = rng.integers(len(sums), size=size)
            contributions = np.column_stack((contributions, tail_sums[final]))
            totals += tail_masses[final]
        means[start : start + size] = _sum_rows(contributions) / totals
    return means


def _require_finite_losses(**sides):
    problems = []
    for side, losses in sides.items():
        count = np.count_nonzero(~np.isfinite(losses))
        if count:
            problems.append(
                f"{side} loss is not finite on {count} positive-weight row(s)"
            )
    if problems:
        raise ValueError("; ".join(problems) + ".")


def paired_score_difference(
    candidate,
    reference,
    *,
    weights=None,
    level=0.95,
    method="iid",
    block_length=None,
    groups=None,
    n_resamples=2000,
    random_state=None,
) -> PairedScoreDifference:
    """Estimate a paired difference in negatively oriented predictive scores.

    Parameters
    ----------
    candidate, reference : array-like, shape (n,)
        Scores in matching row order. A negative mean favors the candidate.
        Log scores must be computed with respect to the same reference measure.
    weights : array-like, shape (n,), optional
        Nonnegative finite row weights, normalized to sum to one. Zero-weight
        rows are removed before any scoring or resampling. On retained rows,
        a NaN or infinite score raises ValueError, including when both scores
        are infinite. At least two positive-weight pairs are required.
    level : float, default=0.95
        Coverage probability of the two-sided interval, strictly between 0 and 1.
    method : {"iid", "block", "group"}, default="iid"
        Normal approximation for independent rows, moving-block bootstrap on
        the retained row order, or whole-group bootstrap.
    block_length : int, optional
        Required for "block", between 1 and n_rows - 1. Draw overlapping
        contiguous blocks uniformly with replacement, without wraparound.
        Truncate the last drawn block to reproduce the retained sample size.
    groups : array-like, shape (n,), optional
        Required for "group". Provide at least two distinct nonmissing labels
        on retained rows. Sample as many groups as observed, with replacement,
        keeping all rows and their weights each time a group is drawn.
    n_resamples : int, default=2000
        Number of bootstrap replicates (at least two). Each replicate
        renormalizes its row weights.
    random_state : int or numpy.random.Generator, optional
        Random generator or seed for bootstrap replicates.

    Returns
    -------
    PairedScoreDifference
        Mean, standard error and interval conditional on the fitted forecasts.
        Bootstrap intervals use empirical percentiles and standard errors use
        the sample standard deviation of the replicate means.

    Notes
    -----
    For normalized weights w and paired differences d, the iid variance
    estimate is sum(w**2 * (d - mean)**2) / (1 - sum(w**2)). Equal weights
    give the sample variance of the differences divided by the sample size.
    The interval is pointwise and does not account for model selection or fit
    uncertainty.
    """
    candidate = np.asarray(candidate, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if candidate.ndim != 1 or candidate.shape != reference.shape:
        raise ValueError("candidate and reference must be vectors with the same shape.")
    if weights is None:
        weights = np.ones(candidate.shape)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != candidate.shape or not np.all(
        np.isfinite(weights) & (weights >= 0)
    ):
        raise ValueError(
            "weights must be a finite nonnegative vector matching the scores."
        )
    if not np.isfinite(level) or not 0 < level < 1:
        raise ValueError("level must be strictly between zero and one.")
    if method not in ("iid", "block", "group"):
        raise ValueError("method must be 'iid', 'block' or 'group'.")
    if (method == "block") != (block_length is not None):
        raise ValueError("Supply block_length exactly when method='block'.")
    if (method == "group") != (groups is not None):
        raise ValueError("Supply groups exactly when method='group'.")

    active = weights > 0
    weights = weights[active]
    n = len(weights)
    _require_finite_losses(candidate=candidate[active], reference=reference[active])
    if n < 2:
        raise ValueError("At least two positive-weight pairs are required.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        differences = candidate[active] - reference[active]
        weights = weights / weights.max()
        weights /= weights.sum()
        if np.any(weights == 0):
            raise ValueError("Normalized positive weights are too small to represent.")
        # When every value lies within a factor of two of the anchor, the
        # subtraction is exact (Sterbenz's lemma). Otherwise centering first
        # can erase smaller observations, especially in bootstrap samples.
        anchor = differences[weights.argmax()]
        if not np.all(
            np.abs(differences * 0.5 - anchor * 0.5)
            <= 0.5 * np.minimum(np.abs(differences), abs(anchor))
        ):
            anchor = 0.0
        offsets = differences - anchor
        center = fsum(weights * offsets)
        mean = float(anchor + center)
        tail = (1 - level) / 2
        if method == "iid":
            # 1 - sum(w**2) == twice the sum of products of distinct weights.
            # This form avoids cancellation when one row has almost all the weight.
            denominator = 2 * (weights[1:] @ np.cumsum(weights[:-1]))
            residuals = offsets - center
            # Recover the part of the mean rounded away at a dominant row.
            deviations = weights * (residuals - fsum(weights * residuals))
            se = np.hypot.reduce(deviations) / np.sqrt(denominator)
            margin = -ndtri(tail) * se
            lower, upper = mean - margin, mean + margin
        else:
            if not isinstance(n_resamples, Integral) or n_resamples < 2:
                raise ValueError("n_resamples must be an integer of at least 2.")
            labels = None
            if groups is not None:
                labels = np.asarray(groups, dtype=object)
                if labels.shape != active.shape:
                    raise ValueError("groups must have the same shape as the scores.")
                labels = labels[active]
            means = _bootstrap_means(
                offsets,
                weights,
                method,
                block_length,
                labels,
                n_resamples,
                np.random.default_rng(random_state),
            )
            se = means.std(ddof=1)
            lower, upper = anchor + np.quantile(means, [tail, 1 - tail])
    return PairedScoreDifference(
        mean, float(se), float(lower), float(upper), level, method, n
    )
