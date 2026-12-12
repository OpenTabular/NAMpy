"""Readable prediction keys retain every contribution across independent fits."""

import pickle

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from nampy.gam import GAM
from nampy.gam.predict.terms import _prediction_term_keys
from nampy.models import GAMLSS, GAMRegressor


def _data():
    rng = np.random.default_rng(7)
    data = pd.DataFrame({"x": rng.uniform(0, 1, 96), "z": rng.uniform(0, 1, 96)})
    data["y"] = 0.4 + np.sin(3 * data.x) + 0.3 * data.z + rng.normal(0, 0.12, len(data))
    return data


def test_smooth_keys_are_stable_across_fits_and_persistence():
    data = _data()
    formula = "y ~ s(x, bs='ps', k=7) + s(z, bs='cr', k=6)"
    first = GAM(formula=formula).fit(data=data)
    second = GAM(formula=formula).fit(data=data)
    for model in (first, second, pickle.loads(pickle.dumps(first))):
        terms = model.predict_terms(data)
        assert set(terms) == {"output", "intercept", "s(x)", "s(z)"}
        assert_allclose(terms["s(x)"], first.predict_terms(data)["s(x)"])
        assert_allclose(terms["output"], terms["intercept"] + terms["s(x)"] + terms["s(z)"])


def test_duplicate_and_reserved_term_keys_do_not_overwrite():
    groups = [{"label": label} for label in ["s(x)", "s(x)", "s(x)[2]", "output", "output"]]
    assert _prediction_term_keys(groups) == ["s(x)", "s(x)[3]", "s(x)[2]", "output[2]", "output[3]"]


def test_distinct_smooths_with_the_same_label_retain_both_contributions():
    data = _data()
    model = GAM(formula="y ~ s(x, bs='cr', k=6) + s(x, bs='ps', k=7)").fit(data=data)
    terms = model.predict_terms(data)
    assert set(terms) == {"output", "intercept", "s(x)", "s(x)[2]"}
    assert_allclose(terms["output"], terms["intercept"] + terms["s(x)"] + terms["s(x)[2]"])


def test_reserved_feature_and_factor_keep_adapter_decomposition():
    data = _data().rename(columns={"z": "output"})
    data["f"] = np.resize(["a", "b", "c"], len(data))
    model = GAMRegressor(formula="y ~ output + f + s(x, k=6)", optimize_smoothing=False).fit(data)
    result = model.predict_components(data)
    assert set(result.terms) == {"output[2]", "f", "s(x)"}
    assert result.term_metadata["output[2]"].features == ("output",)
    assert_allclose(result.link, result.intercept + sum(result.terms.values()))


def test_gamlss_preserves_parameter_names_and_feature_metadata():
    data = _data()
    model = GAMLSS(formula={"mu": "y ~ s(x, k=6)", "sigma": "~s(z, k=5)"}, optimize_smoothing=False).fit(data)
    result = model.predict_components(data)
    assert set(result.terms) == {"mu:s(x, k=6)", "sigma:s(z, k=5)"}
    assert result.term_metadata["mu:s(x, k=6)"].features == ("x",)
    assert result.term_metadata["sigma:s(z, k=5)"].features == ("z",)
    assert_allclose(result.link, result.intercept + sum(result.terms.values()))
