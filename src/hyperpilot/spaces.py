"""Search-space definitions and the helpers that every advisor shares.

A space is a plain dict of ``param -> spec``, which is deliberately boring: the
same structure is sampled by the random advisor, translated into Optuna
``suggest_*`` calls, and serialized into the Gemini prompt. One definition,
three consumers, so the strategies stay genuinely comparable.

Spec forms::

    {"type": "float",       "low": 0.01, "high": 0.5, "log": True}
    {"type": "int",         "low": 100,  "high": 800, "step": 1}
    {"type": "categorical", "choices": ["sqrt", "log2", None]}
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

Space = dict[str, dict[str, Any]]

SEARCH_SPACES: dict[str, Space] = {
    "logistic_regression": {
        "C": {"type": "float", "low": 1e-3, "high": 1e2, "log": True},
        "class_weight": {"type": "categorical", "choices": [None, "balanced"]},
        "solver": {"type": "categorical", "choices": ["lbfgs", "liblinear"]},
    },
    "random_forest": {
        "n_estimators": {"type": "int", "low": 100, "high": 700, "step": 50},
        "max_depth": {"type": "int", "low": 2, "high": 24},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 20},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", None]},
        "class_weight": {"type": "categorical", "choices": [None, "balanced"]},
    },
    "hist_gradient_boosting": {
        "learning_rate": {"type": "float", "low": 0.01, "high": 0.5, "log": True},
        "max_iter": {"type": "int", "low": 100, "high": 600, "step": 25},
        "max_leaf_nodes": {"type": "int", "low": 8, "high": 128},
        "min_samples_leaf": {"type": "int", "low": 5, "high": 60},
        "l2_regularization": {"type": "float", "low": 1e-6, "high": 10.0, "log": True},
    },
    # -- added so a result is not an artefact of one model family --------
    # Three boosting-and-trees families all share an inductive bias. If the
    # LLM's advantage only shows up there it is a fact about boosting, not
    # about hyperparameter search, so the catalogue now spans bagging, a
    # neural net and a kernel method as well.
    "extra_trees": {
        "n_estimators": {"type": "int", "low": 100, "high": 700, "step": 50},
        "max_depth": {"type": "int", "low": 2, "high": 24},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 20},
        "max_features": {"type": "categorical", "choices": ["sqrt", "log2", None]},
        "class_weight": {"type": "categorical", "choices": [None, "balanced"]},
    },
    "mlp": {
        # One hidden layer, width tuned. Depth is left out on purpose: two
        # interacting structural knobs on datasets this size mostly measures
        # how long you are willing to wait.
        # step 4 so the library default width of 100 is reachable; see
        # tests/test_space_defaults.py for why that matters.
        "hidden_layer_size": {"type": "int", "low": 16, "high": 256, "step": 4},
        "alpha": {"type": "float", "low": 1e-6, "high": 1e-1, "log": True},
        "learning_rate_init": {"type": "float", "low": 1e-4, "high": 1e-1, "log": True},
        "activation": {"type": "categorical", "choices": ["relu", "tanh"]},
    },
    "svm": {
        "C": {"type": "float", "low": 1e-2, "high": 1e2, "log": True},
        "gamma": {"type": "float", "low": 1e-4, "high": 1e0, "log": True},
        "kernel": {"type": "categorical", "choices": ["rbf", "poly"]},
        "class_weight": {"type": "categorical", "choices": [None, "balanced"]},
    },
}

MODEL_NAMES = list(SEARCH_SPACES)


def get_space(model_name: str) -> Space:
    if model_name not in SEARCH_SPACES:
        raise KeyError(f"unknown model {model_name!r}; choose from {MODEL_NAMES}")
    return SEARCH_SPACES[model_name]


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
def sample_params(space: Space, rng: np.random.Generator) -> dict[str, Any]:
    """Draw one uniformly random configuration from ``space``."""
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            if spec.get("log"):
                lo, hi = math.log(spec["low"]), math.log(spec["high"])
                params[name] = float(math.exp(rng.uniform(lo, hi)))
            else:
                params[name] = float(rng.uniform(spec["low"], spec["high"]))
        elif kind == "int":
            step = int(spec.get("step", 1))
            lo, hi = int(spec["low"]), int(spec["high"])
            n_steps = (hi - lo) // step
            params[name] = int(lo + step * rng.integers(0, n_steps + 1))
        elif kind == "categorical":
            choices = spec["choices"]
            params[name] = choices[int(rng.integers(0, len(choices)))]
        else:  # pragma: no cover - guarded by validate_space
            raise ValueError(f"unsupported spec type {kind!r} for {name!r}")
    return params


# --------------------------------------------------------------------------
# validation / coercion
# --------------------------------------------------------------------------
def coerce_params(space: Space, params: dict[str, Any]) -> dict[str, Any]:
    """Make an arbitrary dict safe to train with.

    Unknown keys are dropped, numbers are clipped into range and cast to the
    declared type, invalid categoricals fall back to the first choice, and
    missing keys are left out (the estimator default applies). This is the
    guardrail that lets us hand raw LLM output straight to the trainer.
    """
    clean: dict[str, Any] = {}
    for name, value in params.items():
        spec = space.get(name)
        if spec is None:
            continue
        kind = spec["type"]
        try:
            if kind == "float":
                v = float(value)
                if not math.isfinite(v):
                    if math.isnan(v):
                        continue
                    v = spec["high"] if v > 0 else spec["low"]
                clean[name] = float(min(max(v, spec["low"]), spec["high"]))
            elif kind == "int":
                v = float(value)
                if math.isnan(v):
                    continue
                v = min(max(v, spec["low"]), spec["high"])
                lo, step = int(spec["low"]), int(spec.get("step", 1))
                v = lo + step * round((v - lo) / step)
                clean[name] = int(min(v, spec["high"]))
            elif kind == "categorical":
                choices = spec["choices"]
                if value in choices:
                    clean[name] = value
                elif isinstance(value, str) and value.lower() in {"none", "null", ""} and None in choices:
                    clean[name] = None
                else:
                    clean[name] = choices[0]
        except (TypeError, ValueError, OverflowError):
            continue
    return clean


def validate_space(space: Space) -> None:
    """Raise if a space definition is malformed. Used by the test suite."""
    for name, spec in space.items():
        kind = spec.get("type")
        if kind in {"float", "int"}:
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"{name}: numeric spec needs low and high")
            if spec["low"] >= spec["high"]:
                raise ValueError(f"{name}: low must be < high")
            if spec.get("log") and spec["low"] <= 0:
                raise ValueError(f"{name}: log scale needs low > 0")
        elif kind == "categorical":
            if not spec.get("choices"):
                raise ValueError(f"{name}: categorical spec needs choices")
        else:
            raise ValueError(f"{name}: unsupported type {kind!r}")


# --------------------------------------------------------------------------
# prompt rendering
# --------------------------------------------------------------------------
def describe_space(space: Space) -> str:
    """Render a space as compact JSON for an LLM prompt."""
    lines = []
    for name, spec in space.items():
        if spec["type"] == "categorical":
            lines.append(f'  "{name}": one of {json.dumps(spec["choices"])}')
        else:
            scale = "log" if spec.get("log") else "linear"
            lines.append(f'  "{name}": {spec["type"]} in [{spec["low"]}, {spec["high"]}] ({scale} scale)')
    return "{\n" + ",\n".join(lines) + "\n}"


#: One plain sentence per tunable setting, for readers who have never met it.
#:
#: The upload page showed the winning configuration as raw JSON, which tells a
#: reader who already knows the library nothing new and a reader who does not
#: nothing at all. Keyed by the same names as :data:`SEARCH_SPACES`; a setting
#: added there and not here falls back to showing its own name.
PARAM_MEANINGS: dict[str, str] = {
    # hist_gradient_boosting
    "learning_rate": ("How big a correction each round makes. Small is careful and slow, large overshoots."),
    "max_iter": (
        "How many rounds of correction to run. More rounds fit the training data closer, "
        "up to the point of memorising it."
    ),
    "max_leaf_nodes": (
        "How many questions each round may ask. More means finer distinctions and a greater risk of chasing noise."
    ),
    "min_samples_leaf": (
        "The fewest examples a conclusion may rest on. Higher refuses to draw conclusions from a handful of rows."
    ),
    "l2_regularization": (
        "How hard the model is pushed back toward simpler answers. Higher trades a little accuracy for steadiness."
    ),
    # random_forest and extra_trees
    "n_estimators": "How many separate trees vote. More votes steady the answer and cost more time.",
    "max_depth": "How many questions deep any one tree may go.",
    "max_features": (
        "How much of the data each split may look at. Less makes the trees disagree more, "
        "which is what makes the vote worth taking."
    ),
    # mlp
    "hidden_layer_size": (
        "How many units the hidden layer has. More gives it room to represent "
        "something complicated, and room to memorise."
    ),
    "alpha": ("How hard the network is pushed toward smaller weights. Higher is a simpler, steadier model."),
    "learning_rate_init": (
        "How big a step it takes while learning. Too small and it never arrives, too large and it never settles."
    ),
    "activation": "The shape of the curve each unit applies. Changes what it can represent.",
    # svm
    "gamma": (
        "How far the influence of a single training row reaches. Low is broad and "
        "smooth, high lets each row carve out its own pocket."
    ),
    "kernel": "The shape of boundary it is allowed to draw between the two answers.",
    # logistic_regression
    "C": "How much the model is allowed to trust the training data. Lower keeps it cautious.",
    "solver": "The numerical method used to fit it. Affects speed, not what it learns.",
    # shared
    "class_weight": "Whether the rarer answer is given extra weight so it is not ignored.",
}


def explain_params(params: dict) -> list[tuple[str, object, str]]:
    """``(name, value, plain sentence)`` for each setting, for display."""
    return [(name, value, PARAM_MEANINGS.get(name, "")) for name, value in params.items()]
