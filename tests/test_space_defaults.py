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
    ("hist_gradient_boosting", "l2_regularization"): "default is 0.0; the log-scale space starts at 1e-6",
}


def _default_is_reachable(spec: dict, default) -> bool:
    if spec["type"] == "categorical":
        return default in spec["choices"]
    if default is None or not spec["low"] <= default <= spec["high"]:
        return False
    if spec["type"] == "int":
        return (default - spec["low"]) % spec.get("step", 1) == 0
    return True


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_library_defaults_are_inside_the_space(model_name):
    defaults = build_estimator(model_name, {}).get_params()
    for name, spec in get_space(model_name).items():
        if (model_name, name) in KNOWN_GAPS:
            continue
        assert _default_is_reachable(spec, defaults[name]), (
            f"{model_name}.{name}: library default {defaults[name]!r} is outside the declared space"
        )


@pytest.mark.parametrize(("model_name", "name"), sorted(KNOWN_GAPS))
def test_known_gaps_are_still_gaps(model_name, name):
    """If a gap gets closed, remove it from KNOWN_GAPS so the list stays honest."""
    default = build_estimator(model_name, {}).get_params()[name]
    assert not _default_is_reachable(get_space(model_name)[name], default)
