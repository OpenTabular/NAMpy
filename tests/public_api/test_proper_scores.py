"""Independent benchmarks for rowwise proper scoring of scalar distributions."""

import math

import mpmath as mp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from properscoring import crps_gaussian
from scipy import integrate, special, stats

from nampy.diagnostics import proper_scores
from nampy.distributions import (
    AtomMixtureLaw,
    BCCGLaw,
    BCPELaw,
    BCTLaw,
    BetaBinomialLaw,
    BetaLaw,
    DistributionPrediction,
    DistributionSpec,
    GammaLaw,
    LogNormalLaw,
    NegativeBinomialLaw,
    NormalLaw,
    StudentTLaw,
    TruncatedLaw,
    WeibullLaw,
)


def _prediction(law, params, n=1, **context):
    return DistributionPrediction(
        law, {k: np.full(n, v) for k, v in params.items()}, context
    )


def _crps(prediction, observations):
    return proper_scores(prediction, observations, scores=("crps",))["crps"]


def _crps_integral(cdf, sf, y, cuts):
    # Split the mathematical CDF integral at every known discontinuity, at
    # the observation, and at support boundaries before applying QUADPACK.
    edges = sorted({-np.inf, *cuts, y, np.inf})
    terms = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        probability = cdf if high <= y else sf
        value, error = integrate.quad(
            lambda x, fn=probability: fn(x) ** 2,
            low,
            high,
            epsabs=1e-12,
            epsrel=3e-12,
            limit=180,
        )
        assert error < 1e-10 * max(1, value)
        terms.append(value)
    return math.fsum(terms)


@pytest.mark.parametrize(
    "law,params,rv,y,cuts",
    [
        (NormalLaw(), {"loc": 1.2, "scale": 0.8}, stats.norm(1.2, 0.8), -2.0, [1.2]),
        (
            GammaLaw(),
            {"shape": 0.65, "rate": 1.2},
            stats.gamma(0.65, scale=1 / 1.2),
            0.4,
            [0],
        ),
        (
            LogNormalLaw(),
            {"loc": 1.0, "scale": 1.4},
            stats.lognorm(1.4, scale=np.e),
            14,
            [0],
        ),
        (
            WeibullLaw(),
            {"shape": 0.6, "scale": 2},
            stats.weibull_min(0.6, scale=2),
            3,
            [0],
        ),
        (BetaLaw(), {"alpha": 0.4, "beta": 1.9}, stats.beta(0.4, 1.9), 0.25, [0, 1]),
        # Finite first moment, infinite variance; the outcome is far into the tail.
        (
            StudentTLaw(),
            {"loc": 0.8, "scale": 1.3, "df": 1.15},
            stats.t(1.15, loc=0.8, scale=1.3),
            -28,
            [0.8],
        ),
        (
            TruncatedLaw(NormalLaw(), 8, 9),
            {"loc": 0, "scale": 1},
            stats.truncnorm(8, 9),
            8.1,
            [8, 9],
        ),
    ],
    ids=[
        "normal",
        "gamma",
        "lognormal",
        "weibull",
        "beta",
        "heavy-student",
        "far-truncated-normal",
    ],
)
def test_crps_against_independent_cdf_integral(law, params, rv, y, cuts):
    reference = _crps_integral(rv.cdf, rv.sf, y, cuts)
    assert_allclose(
        _crps(_prediction(law, params), [y]), reference, atol=5e-8, rtol=3e-7
    )


@pytest.mark.parametrize(
    "law,latent,extra",
    [
        (BCCGLaw(), stats.norm(), {}),
        (BCTLaw(), stats.t(3.5), {"tau": 3.5}),
        (
            BCPELaw(),
            stats.gennorm(1.5, scale=np.sqrt(special.gamma(2 / 3) / special.gamma(2))),
            {"tau": 1.5},
        ),
    ],
    ids=["bccg", "bct", "bcpe"],
)
def test_box_cox_crps_from_conditioned_latent_distribution(law, latent, extra):
    mu, sigma, nu = 2.5, 0.7, 1.5
    lower = -1 / (sigma * nu)
    normalizer = latent.sf(lower)

    def sf(x):
        if x <= 0:
            return 1.0
        z = ((x / mu) ** nu - 1) / (nu * sigma)
        return latent.sf(z) / normalizer

    reference = _crps_integral(lambda x: 1 - sf(x), sf, 2.1, [0, mu])
    prediction = _prediction(law, dict(mu=mu, sigma=sigma, nu=nu, **extra))
    assert_allclose(_crps(prediction, [2.1]), reference, atol=5e-8, rtol=3e-7)


def test_atom_mixture_crps_integrates_both_sides_of_each_jump():
    rv = stats.norm(-0.4, 1.2)
    a, b = -1.7, 2.3
    pa, pb, pc = 0.2, 0.45, 0.35
    y = [a, 0.0, 3.7]
    prediction = _prediction(
        AtomMixtureLaw(NormalLaw(), (a, b), ("pa", "pb")),
        {"loc": -0.4, "scale": 1.2, "pa": pa, "pb": pb},
        len(y),
    )

    def cdf(x):
        return pc * rv.cdf(x) + pa * (x >= a) + pb * (x >= b)

    def sf(x):
        return pc * rv.sf(x) + pa * (x < a) + pb * (x < b)

    expected = [_crps_integral(cdf, sf, value, [a, b]) for value in y]
    assert_allclose(_crps(prediction, y), expected, atol=5e-8, rtol=3e-7)


@pytest.mark.parametrize(
    "law,params,rv,context,upper",
    [
        (
            BetaBinomialLaw(),
            {"mu": 0.3, "kappa": 5},
            stats.betabinom(13, 1.5, 3.5),
            {"trials": [13] * 4},
            13,
        ),
        (
            NegativeBinomialLaw(),
            {"mean": 4, "dispersion": 0.5},
            stats.nbinom(2, 1 / 3),
            {},
            180,
        ),
    ],
    ids=["beta-binomial", "negative-binomial"],
)
def test_discrete_crps_from_expectations_on_integer_support(
    law, params, rv, context, upper
):
    # The NB remainder of the first absolute moment is below 1e-26 here.
    k = np.arange(upper + 1)
    p = rv.pmf(k)
    y = np.array([-1.25, 0, 2.7, 21.0])
    gini = p @ np.abs(k[:, None] - k) @ p
    expected = np.abs(y[:, None] - k) @ p - 0.5 * gini
    prediction = _prediction(law, params, len(y), **context)
    assert_allclose(_crps(prediction, y), expected, atol=5e-8, rtol=3e-7)


def test_gaussian_reference_across_scales_and_extreme_tails():
    z = np.array([-45.0, -2.0, 0.0, 0.7, 39.0])
    mu = np.array([-2.0, 1.0, 2.0, 3.0, 4.0])
    sd = np.array([3e-5, 0.1, 1.0, 2.0, 1e4])
    y = mu + z * sd
    pred = DistributionPrediction(NormalLaw(), {"loc": mu, "scale": sd})
    assert_allclose(_crps(pred, y), crps_gaussian(y, mu, sd), atol=1e-14, rtol=2e-14)


def test_exponential_extreme_observation_preserves_order_one_correction():
    # Integrating the squared exponential CDF on [0,y] and squared survival
    # beyond y yields y - 3/2 + 2 exp(-y) for a unit-rate exponential.
    y = 1e7
    value = _crps(_prediction(GammaLaw(), {"shape": 1, "rate": 1}), [y])
    assert_allclose(value, y - 1.5, rtol=0, atol=2e-6)


def test_lognormal_long_upper_tail_against_high_precision_log_scale_integration():
    # At y=0 the integral is just S(x)^2. Under t=log(x), its integrand
    # is exp(t)*Phi(-t/sigma)^2. For sigma=3.5 both tails omitted beyond
    # +/-110 contribute less than exp(-110) by the Gaussian tail bound.
    sigma = 3.5
    with mp.workdps(40):
        expected = mp.quad(
            lambda t: mp.exp(t) * mp.ncdf(-t / sigma) ** 2,
            [-110, -16, 0, 8, 24, 50, 110],
        )
    pred = _prediction(LogNormalLaw(), {"loc": 0, "scale": sigma})
    assert_allclose(_crps(pred, [0]), float(expected), atol=5e-8, rtol=3e-7)


def test_scores_at_interval_endpoints_tails_and_missing_rows_are_read_only():
    # The uniform law gives q_tau=tau, hence equalities have exact references.
    params = np.array([1.0, 1.0, 1.0, 1.0, np.nan])
    prediction = DistributionPrediction(BetaLaw(), {"alpha": params, "beta": params})
    y = np.array([-0.2, 0.1, 0.9, 1.4, 0.5])
    scores = proper_scores(prediction, y, tau=0.25, alpha=0.2)
    assert_allclose(scores["interval"], [3.8, 0.8, 0.8, 5.8, np.nan])
    assert_allclose(scores["quantile"], [0.3375, 0.1125, 0.1625, 0.2875, np.nan])
    assert_allclose(scores["log"], [np.inf, 0.0, 0.0, np.inf, np.nan])
    for values in scores.values():
        assert values.shape == y.shape
        assert np.isnan(values[-1])
        assert not values.flags.writeable


@pytest.mark.parametrize(
    "law,params",
    [
        (GammaLaw(), {"shape": 0.5, "rate": 1}),
        (BetaLaw(), {"alpha": 0.5, "beta": 0.5}),
        (WeibullLaw(), {"shape": 0.5, "scale": 1}),
    ],
)
def test_log_loss_keeps_opposite_signs_at_a_density_pole_and_outside_support(
    law, params
):
    predicted = _prediction(law, params, n=2)
    assert_array_equal(
        proper_scores(predicted, [0, -1], scores="log")["log"], [-np.inf, np.inf]
    )


def test_undefined_score_counts_only_observed_rows_with_predictions():
    class UndefinedLog(NormalLaw):
        def evaluate(self, operation, parameters, **kwargs):
            return np.where(parameters["loc"] == 0, np.nan, 0.0)

    predicted = DistributionPrediction(
        UndefinedLog(), {"loc": [0, np.nan, 1, 0, 0], "scale": [1, np.nan, 1, 1, 1]}
    )
    with pytest.raises(ValueError, match="log score is NaN on 2 observed"):
        proper_scores(predicted, [0, 0, 0, 0, np.nan], scores="log")


def test_student_tail_convergence_and_unavailable_bounds_are_distinguished():
    prediction = DistributionPrediction(
        StudentTLaw(), {"df": [0.6, 0.9, 1.3], "loc": [0.0] * 3, "scale": [1.0] * 3}
    )
    with pytest.raises(ArithmeticError, match="crps unavailable on 2 observed.*tail"):
        _crps(prediction, np.zeros(3))
    scores = proper_scores(
        prediction, np.zeros(3), scores=("log", "quantile", "interval")
    )
    for key in ("log", "quantile", "interval"):
        assert np.isfinite(scores[key]).all()
    divergent = DistributionPrediction(
        StudentTLaw(), {"df": [0.25, 0.5], "loc": [0, 0], "scale": [1, 1]}
    )
    assert np.isposinf(_crps(divergent, [0, 2])).all()


def test_cauchy_integral_is_finite_without_a_first_moment():
    y = np.array([0.0, 2.0, -2.0])
    pred = _prediction(StudentTLaw(), {"df": 1, "loc": 0, "scale": 1}, n=len(y))
    oracle = [_crps_integral(stats.cauchy.cdf, stats.cauchy.sf, t, [0]) for t in y]
    assert_allclose(
        oracle, [2 * np.log(2) / np.pi, 1.33863673, 1.33863673], atol=5e-9, rtol=0
    )
    assert_allclose(_crps(pred, y), oracle, rtol=2e-13)


def test_atom_cauchy_mixture_against_squared_cdf_integrals():
    rv = stats.cauchy(loc=2, scale=3)
    y = [0.0, -5.0, 7.0]
    pred = _prediction(
        AtomMixtureLaw(StudentTLaw(), (0.0,), ("p",)),
        {"df": 1, "loc": 2, "scale": 3, "p": 0.43},
        n=len(y),
    )

    def cdf(x):
        return 0.57 * rv.cdf(x) + 0.43 * (x >= 0)

    def sf(x):
        return 0.57 * rv.sf(x) + 0.43 * (x < 0)

    oracle = [_crps_integral(cdf, sf, t, [0]) for t in y]
    assert_allclose(_crps(pred, y), oracle, rtol=2e-13)


def test_moment_restriction_applies_to_the_predictive_law_after_composition():
    # A zero-weight Cauchy component contributes nothing to either energy
    # expectation. Conditioning a Cauchy on a bounded interval also restores
    # its finite first moment.
    params = {"df": 1.0, "loc": 0.0, "scale": 1.0}
    point_mass = _prediction(
        AtomMixtureLaw(StudentTLaw(), (3.5,), ("p",)), {**params, "p": 1}
    )
    assert_allclose(_crps(point_mass, [0.25]), 3.25, atol=1e-7)
    trimmed = _prediction(TruncatedLaw(StudentTLaw(), -1, 1), params)
    # P(X <= x | -1 < X < 1) = 1/2 + (2/pi) atan(x) on [-1,1].
    expected = (
        2 * integrate.quad(lambda x: (0.5 - 2 * np.arctan(x) / np.pi) ** 2, 0, 1)[0]
    )
    assert_allclose(_crps(trimmed, [0.0]), expected, atol=5e-8, rtol=3e-7)


@pytest.mark.parametrize("level", [0, 1, -0.1, np.nan])
@pytest.mark.parametrize(
    "score,parameter", [("interval", "alpha"), ("quantile", "tau")]
)
def test_score_levels_must_be_in_the_open_unit_interval(score, parameter, level):
    pred = _prediction(NormalLaw(), {"loc": 0, "scale": 1})
    with pytest.raises(ValueError):
        proper_scores(pred, [1.0], scores=(score,), **{parameter: level})


def test_response_shape_must_match_prediction_rows():
    pred = _prediction(NormalLaw(), {"loc": 0, "scale": 1}, n=2)
    for invalid in ([0.0], [[1.0], [2.0]]):
        with pytest.raises(ValueError):
            proper_scores(pred, invalid)


def test_crps_equals_integrated_returned_pinball_score():
    prediction = _prediction(BetaLaw(), {"alpha": 2, "beta": 3})
    y = [0.35]

    def integrand(tau):
        return (
            2
            * proper_scores(prediction, y, scores=("quantile",), tau=tau)["quantile"][0]
        )

    reference, error = integrate.quad(
        integrand, 0, 1, points=[stats.beta.cdf(y[0], 2, 3)], epsabs=1e-10, epsrel=1e-10
    )
    assert error < 1e-8
    assert_allclose(_crps(prediction, y), reference, atol=5e-8, rtol=3e-7)


def test_crps_matches_monte_carlo_energy_identity_with_sampling_error():
    prediction = _prediction(
        AtomMixtureLaw(NormalLaw(), (-1.25,), ("p",)), {"loc": 1, "scale": 2, "p": 0.4}
    )
    rng = np.random.default_rng(3820)
    draws = np.where(
        rng.random((2, 60_000)) < 0.4, -1.25, rng.normal(1, 2, (2, 60_000))
    )
    x, independent = draws
    terms = np.abs(x - 0.4) - 0.5 * np.abs(x - independent)
    se = terms.std(ddof=1) / np.sqrt(len(terms))
    assert abs(_crps(prediction, [0.4])[0] - terms.mean()) < 4 * se


def test_positive_affine_transformation_of_scores():
    y = np.array([-4.0, 0.3, 3.5])
    shift, scale = 9.5, 3.25
    before = _prediction(StudentTLaw(), {"df": 4, "loc": 0.5, "scale": 2}, len(y))
    after = _prediction(
        StudentTLaw(), {"df": 4, "loc": shift + scale * 0.5, "scale": 2 * scale}, len(y)
    )
    base = proper_scores(before, y, tau=0.75)
    moved = proper_scores(after, shift + scale * y, tau=0.75)
    assert_allclose(moved["log"], base["log"] + np.log(scale))
    for name in ("crps", "quantile", "interval"):
        assert_allclose(moved[name], scale * base[name], atol=5e-8, rtol=3e-7)


def test_simulated_true_forecast_outscores_shifted_forecast_for_each_score():
    rng = np.random.default_rng(49051)
    y = rng.normal(0.5, 1.2, size=750)
    true = _prediction(NormalLaw(), {"loc": 0.5, "scale": 1.2}, len(y))
    shifted = _prediction(NormalLaw(), {"loc": 2.0, "scale": 1.2}, len(y))
    scores = proper_scores(true, y, tau=0.7)
    shifted_scores = proper_scores(shifted, y, tau=0.7)
    for key in ("log", "crps", "quantile", "interval"):
        assert scores[key].mean() < shifted_scores[key].mean()


def test_missing_required_capability_identified_without_calling_undeclared_operations():
    class MeanOnly:
        spec = DistributionSpec(
            "mean_only", ("m",), frozenset({"mean"}), "v1", "continuous"
        )

        def validate_parameters(self, parameters, *, context):
            pass

        def evaluate(self, operation, parameters, **kwargs):
            assert operation == "mean"
            return parameters["m"]

    prediction = _prediction(MeanOnly(), {"m": 0})
    for score, required in [
        ("log", "log_prob"),
        ("crps", "cdf|quantile"),
        ("interval", "quantile"),
        ("quantile", "quantile"),
    ]:
        for observations in ([0.0], [np.nan]):
            with pytest.raises((ValueError, NotImplementedError), match=required):
                proper_scores(prediction, observations, scores=(score,))


def test_pinball_loss_when_only_the_unweighted_difference_overflows():
    locations = np.array([1.1e308, -1.1e308])
    prediction = DistributionPrediction(
        NormalLaw(), {"loc": locations, "scale": np.ones(2)}
    )
    for tau, expected in [(0.5, [1.1e308, 1.1e308]), (0.25, [1.65e308, 5.5e307])]:
        actual = proper_scores(prediction, -locations, scores="quantile", tau=tau)
        assert_allclose(actual["quantile"], expected, rtol=3e-16)


def test_normal_crps_with_opposite_sign_extremes_and_representable_score():
    # CRPS is homogeneous under positive rescaling. Compute on a unit scale
    # with an independent Gaussian reference before restoring response units.
    loc = np.array([1.1, -1.1])
    expected = crps_gaussian(-loc, loc, 1.0) * 1e308
    prediction = DistributionPrediction(
        NormalLaw(), {"loc": loc * 1e308, "scale": np.full(2, 1e308)}
    )
    assert_allclose(_crps(prediction, -loc * 1e308), expected, rtol=1e-15)


def test_missing_outcome_skips_unresolvable_quantile_and_preserves_row_order():
    law = TruncatedLaw(StudentTLaw(), 0, np.inf)
    prediction = DistributionPrediction(
        law, {"loc": [0, -1e8, 1], "scale": np.ones(3), "df": np.full(3, 3)}
    )
    observed = DistributionPrediction(
        law, {"loc": [0, 1], "scale": np.ones(2), "df": np.full(2, 3)}
    )
    names = ("quantile", "interval", "log")
    actual = proper_scores(prediction, [2, np.nan, 2], scores=names)
    reference = proper_scores(observed, [2, 2], scores=names)
    for name in names:
        assert_allclose(actual[name], [reference[name][0], np.nan, reference[name][1]])
