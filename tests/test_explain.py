"""The explainer panel: it must never crash a page and never invent a number.

All offline. A stub client stands in for Anthropic, so these say nothing
about answer quality and everything about the plumbing around it: that a
missing key is a message rather than an exception, that the page's real
numbers are actually put in front of the model, and that a refusal surfaces
instead of being returned as an empty answer.
"""

from __future__ import annotations

from typing import Any

import pytest

from hyperpilot.explain import (
    DEFAULT_EXPLAIN_MODEL,
    SYSTEM_INSTRUCTION,
    Explainer,
    ExplainerUnavailable,
    build_context,
)


class _Block:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _Response:
    def __init__(self, text: str, stop_reason: str | None = None) -> None:
        self.content = [_Block(text)]
        self.stop_reason = stop_reason


class _Messages:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class _Client:
    def __init__(self, response: Any) -> None:
        self.messages = _Messages(response)


def _wired(response: Any, **kwargs: Any) -> tuple[Explainer, _Client]:
    explainer = Explainer(api_key="test-key", **kwargs)
    client = _Client(response)
    explainer._client = client
    return explainer, client


# -- degrading ---------------------------------------------------------


def test_no_key_is_reported_not_raised_on_construction():
    explainer = Explainer(api_key=None)
    explainer._api_key = None
    assert explainer.available is False
    assert "ANTHROPIC_API_KEY" in explainer.status_note()


def test_asking_without_a_key_raises_a_typed_error():
    explainer = Explainer(api_key=None)
    explainer._api_key = None
    with pytest.raises(ExplainerUnavailable):
        explainer.ask("what is roc-auc")


def test_an_api_failure_is_recorded_and_re_raised():
    explainer, _ = _wired(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        explainer.ask("why", context="- score: 0.8")
    assert "boom" in (explainer.last_error or "")
    assert "erroring" in explainer.status_note()


def test_a_refusal_is_an_error_not_an_empty_answer():
    explainer, _ = _wired(_Response("", stop_reason="refusal"))
    with pytest.raises(RuntimeError):
        explainer.ask("something")


def test_an_empty_question_is_rejected_before_any_call():
    explainer, client = _wired(_Response("unused"))
    with pytest.raises(ValueError):
        explainer.ask("   ")
    assert client.messages.calls == []


# -- grounding ---------------------------------------------------------


def test_the_pages_real_numbers_are_sent_with_the_question():
    """The context is the only defence against a confidently invented result."""
    explainer, client = _wired(_Response("an answer"))
    explainer.ask("is this good?", context="- best roc auc: 0.8439")

    sent = client.messages.calls[0]["messages"][-1]["content"]
    assert "0.8439" in sent
    assert "is this good?" in sent


def test_the_system_prompt_forbids_inventing_results():
    assert "Never invent a result" in SYSTEM_INSTRUCTION
    assert "null result is a result" in SYSTEM_INSTRUCTION


def test_no_context_means_the_question_is_sent_unwrapped():
    explainer, client = _wired(_Response("an answer"))
    explainer.ask("what is roc-auc")
    assert client.messages.calls[0]["messages"][-1]["content"] == "what is roc-auc"


def test_history_is_replayed_but_junk_turns_are_dropped():
    explainer, client = _wired(_Response("an answer"))
    explainer.ask(
        "and then?",
        history=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "system", "content": "not a conversational role"},
            {"role": "user", "content": "   "},
        ],
    )
    roles = [m["role"] for m in client.messages.calls[0]["messages"]]
    assert roles == ["user", "assistant", "user"]


# -- cost ---------------------------------------------------------------


def test_it_defaults_to_the_cheap_model_and_a_short_answer():
    """The advisor's model is a result. This one is a tooltip, and is billed."""
    explainer, client = _wired(_Response("an answer"))
    explainer.ask("what is roc-auc")
    call = client.messages.calls[0]
    assert call["model"] == DEFAULT_EXPLAIN_MODEL == "claude-sonnet-5-5"
    assert call["max_tokens"] <= 1000


def test_the_model_can_be_overridden_without_touching_the_advisor(monkeypatch):
    monkeypatch.setenv("HYPERPILOT_EXPLAIN_MODEL", "claude-haiku-5-5")
    assert Explainer(api_key="k").model == "claude-haiku-5-5"


# -- context rendering --------------------------------------------------


def test_build_context_skips_blanks_and_renders_dicts():
    text = build_context(
        dataset="kc1",
        rows=2109,
        missing=None,
        empty="",
        nothing=[],
        settings={"learning_rate": 0.1, "max_iter": 300},
    )
    assert "- dataset: kc1" in text
    assert "- rows: 2109" in text
    assert "missing" not in text
    assert "empty" not in text
    assert "nothing" not in text
    assert "- settings: learning_rate=0.1, max_iter=300" in text


def test_build_context_turns_underscores_into_words():
    assert "- best validation score: 0.9" in build_context(best_validation_score=0.9)


def test_build_context_of_nothing_is_empty_not_a_stray_header():
    assert build_context() == ""
