"""The search-space contract: sampling stays in bounds, coercion is total."""

from __future__ import annotations

import numpy as np
import pytest

from hyperpilot.spaces import (
    MODEL_NAMES,
    SEARCH_SPACES,
    coerce_params,
    describe_space,
    get_space,
    sample_params,
    validate_space,
)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_declared_space_is_wellformed(model_name):
    validate_space(get_space(model_name))


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_sampling_respects_bounds_and_types(model_name):
    space = get_space(model_name)
    rng = np.random.default_rng(0)
    for _ in range(200):
        params = sample_params(space, rng)
        assert set(params) == set(space)
        for name, value in params.items():
            spec = space[name]
            if spec["type"] == "float":
                assert isinstance(value, float)
                assert spec["low"] <= value <= spec["high"]
            elif spec["type"] == "int":
                assert isinstance(value, int)
                assert spec["low"] <= value <= spec["high"]
            else:
                assert value in spec["choices"]


def test_coerce_clips_out_of_range_values():
    space = {"lr": {"type": "float", "low": 0.01, "high": 0.5, "log": True}}
    assert coerce_params(space, {"lr": 99.0})["lr"] == 0.5
    assert coerce_params(space, {"lr": 1e-9})["lr"] == 0.01


def test_coerce_rounds_ints_and_drops_unknown_keys():
    space = {"n": {"type": "int", "low": 1, "high": 10}}
    assert coerce_params(space, {"n": 4.7}) == {"n": 5}
    assert coerce_params(space, {"nope": 3}) == {}


def test_coerce_handles_bad_categoricals_and_string_none():
    space = {"mf": {"type": "categorical", "choices": ["sqrt", "log2", None]}}
    assert coerce_params(space, {"mf": "banana"})["mf"] == "sqrt"
    assert coerce_params(space, {"mf": "None"})["mf"] is None
    assert coerce_params(space, {"mf": "log2"})["mf"] == "log2"


def test_coerce_survives_garbage_values():
    space = get_space("random_forest")
    garbage = {"n_estimators": "lots", "max_depth": None, "min_samples_leaf": [1, 2]}
    # Nothing raises, and nothing unusable comes out the other side.
    assert coerce_params(space, garbage) == {}


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_description_mentions_every_parameter(model_name):
    text = describe_space(SEARCH_SPACES[model_name])
    for name in SEARCH_SPACES[model_name]:
        assert name in text


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "nan", "inf"])
def test_coerce_never_raises_or_emits_nan(model_name, bad):
    space = get_space(model_name)
    out = coerce_params(space, {name: bad for name in space})
    for name, value in out.items():
        spec = space[name]
        if spec["type"] in {"float", "int"}:
            assert value == value  # not NaN
            assert spec["low"] <= value <= spec["high"]


def test_coerce_infinity_clips_to_bounds():
    space = {"n": {"type": "int", "low": 1, "high": 10}, "x": {"type": "float", "low": 0.1, "high": 2.0}}
    assert coerce_params(space, {"n": float("inf"), "x": float("-inf")}) == {"n": 10, "x": 0.1}


def test_coerce_snaps_ints_to_the_declared_step():
    space = get_space("random_forest")
    assert coerce_params(space, {"n_estimators": 333})["n_estimators"] == 350
    assert coerce_params(space, {"n_estimators": 9999})["n_estimators"] == 700
    assert coerce_params(space, {"n_estimators": 100})["n_estimators"] == 100


def test_every_tunable_setting_has_a_plain_sentence():
    """A setting with no explanation renders as a bare name on the upload page.

    This fails the moment someone adds a knob to SEARCH_SPACES without saying
    what it does, which is the only way the glossary goes stale.
    """
    from hyperpilot.spaces import PARAM_MEANINGS, SEARCH_SPACES

    missing = sorted({name for space in SEARCH_SPACES.values() for name in space if name not in PARAM_MEANINGS})
    assert missing == [], f"no plain-language meaning for: {missing}"


def test_explain_params_pairs_values_with_their_meaning():
    from hyperpilot.spaces import explain_params

    rows = explain_params({"learning_rate": 0.1, "not_a_real_setting": 3})
    assert rows[0][0] == "learning_rate" and rows[0][1] == 0.1 and rows[0][2]
    assert rows[1] == ("not_a_real_setting", 3, "")
