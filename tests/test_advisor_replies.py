"""LLM replies that are valid JSON but the wrong shape must degrade to a random draw, not crash."""

from __future__ import annotations

import json

import pytest

from hyperpilot.search.claude_advisor import ClaudeAdvisor
from hyperpilot.search.gemini import GeminiAdvisor
from hyperpilot.spaces import get_space

SPACE = get_space("random_forest")
ADVISORS = [(GeminiAdvisor, "gemini"), (ClaudeAdvisor, "claude")]


def _advisor(cls, monkeypatch, reply):
    advisor = cls(model_name="random_forest", space=SPACE, seed=2, budget=6, api_key="test-key", batch_size=2)
    monkeypatch.setattr(advisor, "_call_model", lambda prompt: reply)
    return advisor


@pytest.mark.parametrize(("cls", "label"), ADVISORS)
@pytest.mark.parametrize("reply", ["null", "5", '"hello"', "true"])
def test_non_object_json_falls_back_to_random(cls, label, reply, monkeypatch):
    advisor = _advisor(cls, monkeypatch, reply)
    suggestion = advisor.suggest()
    assert suggestion.source == f"{label}:fallback-random"
    assert advisor.stats["api_failures"] == 1


@pytest.mark.parametrize(("cls", "label"), ADVISORS)
def test_top_level_list_of_proposals_is_accepted(cls, label, monkeypatch):
    reply = json.dumps([{"params": {"max_depth": 6}, "rationale": "list reply"}])
    advisor = _advisor(cls, monkeypatch, reply)
    suggestion = advisor.suggest()
    assert suggestion.source == label
    assert suggestion.params["max_depth"] == 6


@pytest.mark.parametrize(("cls", "label"), ADVISORS)
@pytest.mark.parametrize("params", [[1, 2], "max_depth=6", 7])
def test_non_dict_params_are_skipped(cls, label, params, monkeypatch):
    reply = json.dumps({"proposals": [{"params": params}]})
    advisor = _advisor(cls, monkeypatch, reply)
    suggestion = advisor.suggest()
    assert suggestion.source == f"{label}:fallback-random"
    assert advisor.stats["proposals_accepted"] == 0
