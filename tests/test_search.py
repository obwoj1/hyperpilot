"""Advisor behaviour, including the Gemini failure modes (no network needed)."""

from __future__ import annotations

import json

import pytest

from hyperpilot.search import STRATEGIES, build_advisor
from hyperpilot.search.base import call_with_backoff, is_retryable
from hyperpilot.search.claude_advisor import ClaudeAdvisor
from hyperpilot.search.gemini import GeminiAdvisor, _extract_json
from hyperpilot.search.prompts import build_prompt
from hyperpilot.spaces import get_space

SPACE = get_space("random_forest")


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_strategy_suggests_legal_configurations(strategy):
    advisor = build_advisor(strategy, model_name="random_forest", space=SPACE, seed=5, budget=4)
    for i in range(4):
        suggestion = advisor.suggest()
        for name, value in suggestion.params.items():
            spec = SPACE[name]
            if spec["type"] == "categorical":
                assert value in spec["choices"]
            else:
                assert spec["low"] <= value <= spec["high"]
        advisor.observe(
            {"trial_number": i, "params": suggestion.params, "score": 0.5 + i / 100, "advisor_meta": suggestion.meta}
        )


def test_unknown_strategy_is_rejected():
    with pytest.raises(KeyError):
        build_advisor("telepathy", model_name="random_forest", space=SPACE)


def test_optuna_learns_from_reported_scores():
    advisor = build_advisor("optuna", model_name="random_forest", space=SPACE, seed=1)
    for i in range(8):
        suggestion = advisor.suggest()
        advisor.observe({"trial_number": i, "params": suggestion.params, "score": 0.6, "advisor_meta": suggestion.meta})
    assert advisor.best_score() == 0.6
    assert len(advisor.history) == 8


# -- Gemini: the interesting part is what happens when it misbehaves -------
def test_gemini_without_api_key_falls_back_and_says_so():
    advisor = GeminiAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=3)
    assert advisor.status == "no-api-key"
    suggestion = advisor.suggest()
    assert suggestion.source == "gemini:fallback-random"
    assert advisor.stats["fallback_random"] == 1
    assert "GEMINI_API_KEY" in advisor.status_note()


def _stub_advisor(monkeypatch, reply):
    advisor = GeminiAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=6, api_key="test-key", batch_size=2)
    monkeypatch.setattr(advisor, "_call_model", lambda prompt: reply)
    return advisor


def test_gemini_proposals_are_used_when_valid(monkeypatch):
    reply = json.dumps(
        {"proposals": [{"params": {"n_estimators": 300, "max_depth": 8}, "rationale": "mid-range start"}]}
    )
    advisor = _stub_advisor(monkeypatch, reply)
    suggestion = advisor.suggest()
    assert suggestion.source == "gemini"
    assert suggestion.params["n_estimators"] == 300
    assert suggestion.rationale == "mid-range start"
    assert advisor.stats["proposals_accepted"] == 1


def test_gemini_out_of_range_values_are_clipped(monkeypatch):
    reply = json.dumps({"proposals": [{"params": {"n_estimators": 99999, "max_depth": -5}}]})
    advisor = _stub_advisor(monkeypatch, reply)
    params = advisor.suggest().params
    assert params["n_estimators"] == 700
    assert params["max_depth"] == 2


def test_gemini_markdown_fenced_reply_is_parsed(monkeypatch):
    reply = '```json\n{"proposals": [{"params": {"max_depth": 6}}]}\n```'
    advisor = _stub_advisor(monkeypatch, reply)
    assert advisor.suggest().params["max_depth"] == 6


def test_gemini_api_error_degrades_to_random(monkeypatch):
    advisor = GeminiAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=3, api_key="k")

    def boom(prompt):
        raise RuntimeError("503 service unavailable")

    monkeypatch.setattr(advisor, "_call_model", boom)
    suggestion = advisor.suggest()
    assert suggestion.source == "gemini:fallback-random"
    assert advisor.stats["api_failures"] == 1
    assert "503" in advisor.stats["last_error"]


def test_gemini_duplicate_proposals_are_rejected(monkeypatch):
    reply = json.dumps({"proposals": [{"params": {"max_depth": 7}}, {"params": {"max_depth": 7}}]})
    advisor = _stub_advisor(monkeypatch, reply)
    advisor.suggest()
    assert advisor.stats["proposals_rejected_duplicate"] == 1


# -- Claude: the same guardrails, a different provider ---------------------
def _stub_claude(monkeypatch, reply):
    advisor = ClaudeAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=6, api_key="test-key", batch_size=2)
    monkeypatch.setattr(advisor, "_call_model", lambda prompt: reply)
    return advisor


def test_claude_without_api_key_falls_back_and_says_so(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    advisor = ClaudeAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=3)
    assert advisor.status == "no-api-key"
    suggestion = advisor.suggest()
    assert suggestion.source == "claude:fallback-random"
    assert advisor.stats["fallback_random"] == 1
    assert "ANTHROPIC_API_KEY" in advisor.status_note()


def test_claude_proposals_are_used_when_valid(monkeypatch):
    reply = json.dumps(
        {"proposals": [{"params": {"n_estimators": 300, "max_depth": 8}, "rationale": "mid-range start"}]}
    )
    advisor = _stub_claude(monkeypatch, reply)
    suggestion = advisor.suggest()
    assert suggestion.source == "claude"
    assert suggestion.params["n_estimators"] == 300
    assert advisor.stats["proposals_accepted"] == 1


def test_claude_out_of_range_values_are_clipped(monkeypatch):
    reply = json.dumps({"proposals": [{"params": {"n_estimators": 99999, "max_depth": -5}}]})
    advisor = _stub_claude(monkeypatch, reply)
    params = advisor.suggest().params
    assert params["n_estimators"] == 700
    assert params["max_depth"] == 2


def test_claude_markdown_fenced_reply_is_parsed(monkeypatch):
    reply = '```json\n{"proposals": [{"params": {"max_depth": 6}}]}\n```'
    advisor = _stub_claude(monkeypatch, reply)
    assert advisor.suggest().params["max_depth"] == 6


def test_claude_api_error_degrades_to_random(monkeypatch):
    advisor = ClaudeAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=3, api_key="k")

    def boom(prompt):
        raise RuntimeError("529 overloaded")

    monkeypatch.setattr(advisor, "_call_model", boom)
    suggestion = advisor.suggest()
    assert suggestion.source == "claude:fallback-random"
    assert advisor.stats["api_failures"] == 1
    assert "529" in advisor.stats["last_error"]


def test_claude_duplicate_proposals_are_rejected(monkeypatch):
    reply = json.dumps({"proposals": [{"params": {"max_depth": 7}}, {"params": {"max_depth": 7}}]})
    advisor = _stub_claude(monkeypatch, reply)
    advisor.suggest()
    assert advisor.stats["proposals_rejected_duplicate"] == 1


def test_claude_does_not_send_sampling_parameters():
    """Current Claude models reject temperature; the registry may still pass it."""
    advisor = ClaudeAdvisor(model_name="random_forest", space=SPACE, seed=2, budget=3, temperature=0.8)
    assert not hasattr(advisor, "temperature")


def test_json_extraction_tolerates_surrounding_prose():
    assert _extract_json('Sure! {"a": 1} hope that helps') == {"a": 1}


def test_prompt_contains_space_history_and_budget():
    prompt = build_prompt(
        model_name="random_forest",
        space=SPACE,
        dataset_summary={"name": "adult", "n_train": 100},
        metric="roc_auc",
        history=[{"trial_number": 0, "params": {"max_depth": 4}, "score": 0.81, "score_std": 0.01}],
        n_proposals=2,
        budget_remaining=9,
    )
    assert "random_forest" in prompt
    assert "max_depth" in prompt
    assert "0.8100" in prompt
    assert "9 trial(s) remain" in prompt


def test_hybrid_switches_phase_at_the_warm_start_boundary():
    advisor = build_advisor("hybrid", model_name="random_forest", space=SPACE, seed=4, budget=8, warm_start=2)
    assert advisor.phase.endswith("-warm-start")
    for i in range(2):
        suggestion = advisor.suggest()
        advisor.observe({"trial_number": i, "params": suggestion.params, "score": 0.7, "advisor_meta": suggestion.meta})
    assert advisor.phase == "optuna-tpe"
    assert advisor.suggest().source == "hybrid:optuna"


# -- rate limits are worth waiting out, not giving up on -------------------
def test_backoff_retries_a_rate_limit_then_succeeds():
    calls = {"n": 0}
    slept: list[float] = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        return "ok"

    out = call_with_backoff(flaky, attempts=4, base_delay=0.01, sleep=slept.append)
    assert out == "ok"
    assert calls["n"] == 3
    assert len(slept) == 2 and slept[1] > slept[0]  # exponential


def test_backoff_does_not_retry_a_bad_request():
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise ValueError("400 invalid argument")

    with pytest.raises(ValueError):
        call_with_backoff(broken, attempts=4, base_delay=0.01, sleep=lambda _: None)
    assert calls["n"] == 1, "a bad request will not fix itself; retrying it wastes the budget"


def test_backoff_gives_up_and_reraises_so_the_caller_can_fall_back():
    def always_limited():
        raise RuntimeError("429 rate limit")

    with pytest.raises(RuntimeError):
        call_with_backoff(always_limited, attempts=2, base_delay=0.01, sleep=lambda _: None)


@pytest.mark.parametrize(
    "message, retryable",
    [
        ("429 RESOURCE_EXHAUSTED", True),
        ("503 Service Unavailable", True),
        ("529 overloaded_error", True),
        ("400 invalid request", False),
        ("401 authentication failed", False),
    ],
)
def test_which_errors_count_as_retryable(message, retryable):
    assert is_retryable(RuntimeError(message)) is retryable


def test_advisor_counts_its_retries(monkeypatch):
    """A quota blip must show up in advisor_stats, not vanish into a random draw."""
    advisor = ClaudeAdvisor(
        model_name="random_forest", space=SPACE, seed=2, budget=6, api_key="k", retry_attempts=3, retry_base_delay=0.0
    )
    calls = {"n": 0}

    def flaky(prompt):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return json.dumps({"proposals": [{"params": {"max_depth": 9}}]})

    monkeypatch.setattr(advisor, "_call_model", flaky)
    suggestion = advisor.suggest()
    assert suggestion.source == "claude", "the retry should have rescued this trial"
    assert advisor.stats["api_retries"] == 2
    assert advisor.stats["fallback_random"] == 0
