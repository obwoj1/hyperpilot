"""The library defaults should be reachable from the declared search spaces.

The headroom screen compares "best configuration found" against "library defaults".
If a default sits outside the space, a search can never reproduce the baseline and
that comparison is quietly unfair. Known gaps are listed explicitly so a new one
fails the test instead of slipping in.
"""

from __future__ import annotations

import pytest

from hyperpilot.models import build_estimator
from hyperpilot.spaces import MODEL_NAMES, get_space

# (model, parameter) -> why the library default cannot be sampled from the space.
KNOWN_GAPS = {
    ("random_forest", "max_depth"): "default is None (unbounded); the space only allows 2-24",
    ("extra_trees", "max_depth"): "default is None (unbounded); the space only allows 2-24",
    ("hist_gradient_boosting", "l2_regularization"): "default is 0.0; the log-scale space starts at 1e-6",
    ("svm", "gamma"): "default is the string 'scale'; the space searches gamma numerically",
}

# Where the space's name is not the estimator's name, because the space holds
# a plain scalar and the estimator wants something structured.
ALIASES = {
    ("mlp", "hidden_layer_size"): lambda params: params["hidden_layer_sizes"][0],
}


def _default_is_reachable(spec: dict, default) -> bool:
    if spec["type"] == "categorical":
        return default in spec["choices"]
    try:
        if default is None or not spec["low"] <= default <= spec["high"]:
            return False
        if spec["type"] == "int":
            return (default - spec["low"]) % spec.get("step", 1) == 0
    except TypeError:
        # A default of a different kind entirely, such as SVC's gamma="scale".
        # Not comparable with the bounds, so not reachable from this space.
        return False
    return True


def _default_for(model_name: str, name: str, params: dict):
    alias = ALIASES.get((model_name, name))
    return alias(params) if alias else params[name]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_library_defaults_are_inside_the_space(model_name):
    defaults = build_estimator(model_name, {}).get_params()
    for name, spec in get_space(model_name).items():
        if (model_name, name) in KNOWN_GAPS:
            continue
        value = _default_for(model_name, name, defaults)
        assert _default_is_reachable(spec, value), (
            f"{model_name}.{name}: library default {value!r} is outside the declared space"
        )


@pytest.mark.parametrize(("model_name", "name"), sorted(KNOWN_GAPS))
def test_known_gaps_are_still_gaps(model_name, name):
    """If a gap gets closed, remove it from KNOWN_GAPS so the list stays honest."""
    default = _default_for(model_name, name, build_estimator(model_name, {}).get_params())
    assert not _default_is_reachable(get_space(model_name)[name], default)
