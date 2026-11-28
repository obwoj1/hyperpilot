"""Claude-powered advisor.

Mirrors :mod:`hyperpilot.search.gemini` exactly: same prompt, same guardrails,
same statistics. Only the provider differs, which is the point -- the advisor
contract is narrow enough that swapping the LLM changes nothing else about the
measurement.

Everything about the call is defensive:

* responses are coerced into the declared space (:func:`coerce_params`), so a
  hallucinated value becomes a clipped legal value rather than a crash;
* duplicates of configurations already tried are dropped;
* any failure (missing key, network, bad JSON, empty batch) degrades to a
  random draw and is counted, and the trial is labelled
  ``claude:fallback-random`` so the leaderboard never silently credits the LLM
  for a random result.
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import get_settings
from .base import Advisor, Suggestion, call_with_backoff
from .gemini import _extract_json, _signature
from .prompts import SYSTEM_INSTRUCTION, build_prompt

log = logging.getLogger(__name__)


class ClaudeAdvisor(Advisor):
    """Ask Claude for a batch of configurations, validate hard, serve one per trial."""

    name = "claude"

    def __init__(
        self,
        *,
        dataset_summary: dict[str, Any] | None = None,
        metric: str = "roc_auc",
        budget: int = 20,
        batch_size: int = 4,
        api_key: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        retry_attempts: int = 4,
        retry_base_delay: float = 2.0,
        **kwargs: Any,
    ) -> None:
        # ``temperature`` is accepted by the registry for symmetry with the
        # Gemini advisor but deliberately not forwarded: current Claude models
        # reject non-default sampling parameters.
        kwargs.pop("temperature", None)
        super().__init__(**{k: v for k, v in kwargs.items() if k in {"model_name", "space", "seed"}})
        settings = get_settings()
        self.dataset_summary = dataset_summary or {}
        self.metric = metric
        self.budget = budget
        self.batch_size = max(1, batch_size)
        self.model = model or settings.anthropic_model
        self.effort = effort or settings.anthropic_effort
        self._api_key = api_key or settings.anthropic_api_key
        self._enabled = bool(self._api_key) and settings.anthropic_enabled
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
        log.info("Claude call attempt %d failed (%s); retrying in %.1fs", attempt, type(exc).__name__, delay)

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
            "no-api-key": "ANTHROPIC_API_KEY is not set - the advisor is falling back to random search.",
            "disabled": "Claude is switched off via HYPERPILOT_CLAUDE_ENABLED.",
            "error": f"Claude calls are failing: {self.stats['last_error']}",
            "live": f"Claude advisor live on {self.model}.",
        }[self.status]

    # -- client -------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic  # imported lazily so the dep stays optional

            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def _call_model(self, prompt: str) -> str:
        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=8000,
            system=SYSTEM_INSTRUCTION,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(response, "stop_reason", None) == "refusal":
            raise RuntimeError("Claude declined the request")
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text")

    # -- proposal plumbing --------------------------------------------
    def _refill(self) -> None:
        """Ask Claude for a batch; leave the queue empty if anything fails."""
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
            log.warning("Claude advisor call failed: %s", self.stats["last_error"])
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
                    source="claude",
                    rationale=str(item.get("rationale", ""))[:300],
                    meta={"model": self.model, "advisor": "claude"},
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
            source="claude:fallback-random",
            rationale=self.status_note(),
        )
        self._seen.add(_signature(suggestion.params))
        return suggestion

    def observe(self, trial: dict[str, Any]) -> None:
        super().observe(trial)
        self._seen.add(_signature(trial.get("params", {})))
