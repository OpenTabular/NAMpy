"""Numerical checks of paired means, sampling units and interval coverage."""

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.stats import norm

from nampy.diagnostics.paired import paired_score_difference


def test_weighted_interval_and_positive_weight_policy():
    candidate = np.array([1.0, 3.0, np.inf, 7.0, np.nan])
    reference = np.array([0.5, 5.0, np.inf, 3.0, 1.0])
    weights = np.array([2, 1, 0, 3, 0])
    result = paired_score_difference(candidate, reference, weights=weights, level=0.90)
    d = np.array([0.5, -2.0, 4.0])
    w = np.array([2, 1, 3]) / 6
    mean = np.average(d, weights=w)
    se = np.sqrt(np.sum(w**2 * (d - mean) ** 2) / (1.0 - np.sum(w**2)))
    assert result.mean == pytest.approx(mean)
    assert result.standard_error == pytest.approx(se)
    assert result.lower == pytest.approx(mean - norm.ppf(0.95) * se)
    assert result.upper == pytest.approx(mean + norm.ppf(0.95) * se)
    assert result.n_rows == 3
    for invalid in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="finite"):
            paired_score_difference([invalid, 1.0], [invalid, 2.0])


def test_paired_inference_retains_small_differences_among_large_values():
    result = paired_score_difference([1e16, -1e16, 1], [0, 0, 0])
    assert result.mean == pytest.approx(1 / 3)
    result = paired_score_difference(
        [1e16, 0.1, 0.2],
        [0, 0, 0],
        method="group",
        groups=[1, 2, 3],
        random_state=2,
        n_resamples=2000,
    )
    assert result.lower == pytest.approx(0.1)


def test_unavailable_pair_reports_the_count_for_each_side_on_positive_weight_rows():
    with pytest.raises(
        ValueError,
        match=r"candidate loss.*2 positive-weight.*reference loss.*1 positive-weight",
    ):
        paired_score_difference(
            [np.nan, -np.inf, 3, np.inf], [0, np.inf, 2, np.nan], weights=[1, 1, 1, 0]
        )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "block", "block_length": 3},
        {"method": "group", "groups": [2, 2, 1, 1, 3]},
    ],
)
def test_orientation_identical_candidates_and_seed(options):
    a = np.array([2.0, 5.0, 6.0, -1.0, 10.0])
    b = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    params = dict(n_resamples=251, random_state=805, **options)
    ab = paired_score_difference(a, b, **params)
    ba = paired_score_difference(b, a, **params)
    same = paired_score_difference(a, a, **params)
    assert (same.mean, same.standard_error, same.lower, same.upper) == (0, 0, 0, 0)
    assert ab == paired_score_difference(a, b, **params)
    np.testing.assert_allclose(
        [ab.mean, ab.standard_error, ab.lower, ab.upper],
        [-ba.mean, ba.standard_error, -ba.upper, -ba.lower],
    )
    if not options:
        assert ab.standard_error == pytest.approx((a - b).std(ddof=1) / np.sqrt(len(a)))


@pytest.mark.parametrize("method", ["group", "block"])
def test_bootstrap_matches_resampling_whole_weighted_units(method):
    d = np.array([1.0, 0.0, 1000.0, -3.0, 5.0, 12.0, 2.0])
    weights = np.array([1, 3, 0, 4, 1, 1, 2])
    labels = np.array(["a", "b", None, "a", "b", "a", "c"])
    kwargs = {"groups": labels} if method == "group" else {"block_length": 2}
    count = 59
    result = paired_score_difference(
        d,
        np.zeros_like(d),
        weights=weights,
        method=method,
        random_state=73,
        n_resamples=count,
        level=0.8,
        **kwargs,
    )
    valid = np.flatnonzero(weights)
    if method == "group":
        units = [np.flatnonzero(labels == group) for group in ("a", "b", "c")]
    else:
        units = [valid[i : i + 2] for i in range(5)]
    rng = np.random.default_rng(73)
    means = []
    for _ in range(count):
        indices = np.concatenate([units[j] for j in rng.integers(len(units), size=3)])
        means.append(np.average(d[indices], weights=weights[indices]))
    assert result.standard_error == pytest.approx(np.std(means, ddof=1))
    np.testing.assert_allclose(
        [result.lower, result.upper], np.quantile(means, [0.1, 0.9])
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"weights": [1, 0, 0]}, "two"),
        ({"weights": [1, -1, 1]}, "weights"),
        ({"level": 1}, "level"),
        ({"method": "moving"}, "method"),
        ({"block_length": 2}, "block_length"),
        ({"method": "block", "block_length": 3}, "block_length"),
        ({"method": "group", "groups": ["a", "a", "a"]}, "two groups"),
        ({"method": "group", "groups": ["a", "b", np.nan]}, "missing"),
        ({"method": "group", "groups": ["a", "b"]}, "shape"),
        ({"method": "block", "block_length": 1, "n_resamples": 1}, "n_resamples"),
    ],
)
def test_invalid_intervals(kwargs, message):
    with pytest.raises(ValueError, match=message):
        paired_score_difference([0, 1, 2], [0, 0, 0], **kwargs)


def _coverage(repetitions, n, n_resamples, block_length, seed):
    """Generate paired differences with known mean zero and unit variance."""
    rng = np.random.default_rng(seed)
    bootstrap_rng = np.random.default_rng(seed + 1)
    covered = np.zeros(3, dtype=int)
    zero = np.zeros(n)
    rho = 0.65
    for _ in range(repetitions):
        iid = rng.standard_normal(n)
        innovations = rng.standard_normal(n) * np.sqrt(1 - rho**2)
        innovations[0] = rng.standard_normal()  # Stationary initial law.
        ar = lfilter([1.0], [1.0, -rho], innovations)
        results = [
            paired_score_difference(iid, zero),
            paired_score_difference(ar, zero),
            paired_score_difference(
                ar,
                zero,
                method="block",
                block_length=block_length,
                random_state=bootstrap_rng,
                n_resamples=n_resamples,
            ),
        ]
        covered += [result.lower <= 0 <= result.upper for result in results]
    return covered / repetitions


def test_seeded_coverage_under_independence_and_serial_dependence():
    iid, ar_iid, ar_block = _coverage(200, 320, 299, 16, 4162)
    assert 0.89 <= iid <= 0.99
    assert ar_iid < 0.80
    assert ar_block > 0.85
    assert abs(ar_block - 0.95) < abs(ar_iid - 0.95)
