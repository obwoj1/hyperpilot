"""Gemini-powered advisor.

The advisor asks Gemini for a small batch of configurations, validates them
hard, and serves them one per trial. Everything about the call is defensive:

* responses are coerced into the declared space (:func:`coerce_params`), so a
  hallucinated value becomes a clipped legal value rather than a crash;
* duplicates of configurations already tried are dropped;
* any failure (missing key, network, bad JSON, empty batch) degrades to a
  random draw and is counted, and the trial is labelled
  ``gemini:fallback-random`` so the leaderboard never silently credits the LLM
  for a random result.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..config import get_settings
from .base import Advisor, Suggestion, call_with_backoff
from .prompts import SYSTEM_INSTRUCTION, build_prompt

log = logging.getLogger(__name__)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    """Parse a model reply that should be JSON but might be fenced or chatty."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(text)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    # Valid JSON is not the same as the right shape: a bare list of proposals is
    # accepted, anything else that is not an object is treated as a failed call.
    if isinstance(parsed, list):
        parsed = {"proposals": parsed}
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _signature(params: dict[str, Any]) -> str:
    def norm(v: Any) -> Any:
        return round(v, 6) if isinstance(v, float) else v

    return json.dumps({k: norm(v) for k, v in sorted(params.items())}, default=str)


class GeminiAdvisor(Advisor):
    name = "gemini"

    def __init__(
        self,
        *,
        dataset_summary: dict[str, Any] | None = None,
        metric: str = "roc_auc",
        budget: int = 20,
        batch_size: int = 4,
        temperature: float = 0.8,
        api_key: str | None = None,
        model: str | None = None,
        retry_attempts: int = 4,
        retry_base_delay: float = 2.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        settings = get_settings()
        self.dataset_summary = dataset_summary or {}
        self.metric = metric
        self.budget = budget
        self.batch_size = max(1, batch_size)
        self.temperature = temperature
        self.model = model or settings.gemini_model
        self._api_key = api_key or settings.gemini_api_key
        self._enabled = bool(self._api_key) and settings.gemini_enabled
        self._client: Any = None
        self._queue: list[Suggestion] = []
        self._seen: set[str] = set()
        self.retry_attempts = retry_attempts
        self.retry_base_delay = retry_base_delay
        self.stats = {
            "api_calls": 0,
            "api_retries": 0,
            "api_failures": 0,
            "proposals_accepted": 0,
            "proposals_rejected_duplicate": 0,
            "fallback_random": 0,
            "last_error": None,
        }

    def _note_retry(self, attempt: int, exc: BaseException, delay: float) -> None:
        """A rate limit is worth waiting out; record that we did."""
        self.stats["api_retries"] += 1
        log.info("Gemini call attempt %d failed (%s); retrying in %.1fs", attempt, type(exc).__name__, delay)

    # -- status -------------------------------------------------------
    @property
    def status(self) -> str:
        if not self._api_key:
            return "no-api-key"
        if not self._enabled:
            return "disabled"
        if self.stats["api_failures"] and not self.stats["api_calls"]:
            return "error"
        return "live"

    def status_note(self) -> str:
        return {
            "no-api-key": "GEMINI_API_KEY is not set - the advisor is falling back to random search.",
            "disabled": "Gemini is switched off via HYPERPILOT_GEMINI_ENABLED.",
            "error": f"Gemini calls are failing: {self.stats['last_error']}",
            "live": f"Gemini advisor live on {self.model}.",
        }[self.status]

    # -- client -------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai  # imported lazily so the dep stays optional

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _call_model(self, prompt: str) -> str:
        from google.genai import types

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""

    # -- proposal plumbing --------------------------------------------
    def _refill(self) -> None:
        """Ask Gemini for a batch; leave the queue empty if anything fails."""
        if not self._enabled:
            return

        n = min(self.batch_size, max(1, self.budget - len(self.history)))
        prompt = build_prompt(
            model_name=self.model_name,
            space=self.space,
            dataset_summary=self.dataset_summary,
            metric=self.metric,
            history=self.history,
            n_proposals=n,
            budget_remaining=max(0, self.budget - len(self.history)),
        )

        try:
            raw = call_with_backoff(
                lambda: self._call_model(prompt),
                attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
                on_retry=self._note_retry,
            )
            payload = _extract_json(raw)
            self.stats["api_calls"] += 1
        except Exception as exc:
            self.stats["api_failures"] += 1
            self.stats["last_error"] = f"{type(exc).__name__}: {exc}"
            log.warning("Gemini advisor call failed: %s", self.stats["last_error"])
            return

        proposals = payload.get("proposals")
        if isinstance(proposals, dict):
            proposals = [proposals]
        if not isinstance(proposals, list):
            proposals = [payload] if "params" in payload else []

        for item in proposals:
            if not isinstance(item, dict):
                continue
            params = self.safe(item.get("params") or {})
            if not params:
                continue
            sig = _signature(params)
            if sig in self._seen:
                self.stats["proposals_rejected_duplicate"] += 1
                continue
            self._seen.add(sig)
            self.stats["proposals_accepted"] += 1
            self._queue.append(
                Suggestion(
                    params=params,
                    source="gemini",
                    rationale=str(item.get("rationale", ""))[:300],
                    meta={"model": self.model, "advisor": "gemini"},
                )
            )

    # -- contract -----------------------------------------------------
    def suggest(self) -> Suggestion:
        if not self._queue:
            self._refill()

        if self._queue:
            return self._queue.pop(0)

        self.stats["fallback_random"] += 1
        suggestion = self.random_suggestion(
            source="gemini:fallback-random",
            rationale=self.status_note(),
        )
        self._seen.add(_signature(suggestion.params))
        return suggestion

    def observe(self, trial: dict[str, Any]) -> None:
        super().observe(trial)
        self._seen.add(_signature(trial.get("params", {})))
