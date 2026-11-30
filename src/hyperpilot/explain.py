"""A small Claude-backed explainer for the dashboard.

Separate from ``search/`` on purpose. The advisors are part of the experiment:
what they propose is the thing being measured, so their prompts, their model
and their failure accounting are all load-bearing. This is not. It answers
"what is ROC-AUC" for somebody reading the page, and nothing it says ever
reaches a trial, a score or a table.

Keeping it apart means the experiment's one invariant still holds. Swapping
the explainer's model, or turning it off entirely, cannot change a result.

It runs on Sonnet rather than the advisor's Opus because the questions are
short and definitional. The two are configured independently
(``HYPERPILOT_EXPLAIN_MODEL``) so making the advisor more capable does not
quietly make every tooltip more expensive.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from .config import get_settings
from .search.base import call_with_backoff

log = logging.getLogger(__name__)

#: Cheap and fast. The explainer answers definitional questions about a page
#: the reader is already looking at; it is not reasoning about a search space.
DEFAULT_EXPLAIN_MODEL = "claude-sonnet-5-5"

#: Short answers keep this affordable and, more importantly, readable. A
#: paragraph that has to fit beside a chart is a better answer than an essay.
MAX_ANSWER_TOKENS = 700

SYSTEM_INSTRUCTION = """\
You are the explainer panel inside HyperPilot, a student research dashboard \
that compares ways of choosing machine-learning hyperparameters.

Who you are talking to: someone reading the dashboard who may have no \
machine-learning background at all. Teammates, a professor, a classmate.

How to answer:
- Short. Two or three sentences for a definition. A few more only if asked \
for a walkthrough.
- Plain words first. If a technical term is unavoidable, define it in the \
same breath.
- Concrete over abstract. Prefer "take two rows at random" to "consider the \
expectation over the joint distribution".
- No em dashes. Use commas, full stops or parentheses.
- No bullet lists unless the question genuinely has parallel parts.
- Never open with a compliment or a restatement of the question.

What the project is, so your answers fit it:
- Four ways of choosing settings are compared on identical terms: random \
search, Optuna's TPE, an LLM advisor, and the LLM warm-starting TPE.
- They share one training loop, one search space, one objective and one data \
split. Only the chooser changes. That is what makes the comparison mean \
anything.
- The claim under test is fewer trials to reach a given score, not a better \
final score.
- Data is cut three ways: train tunes, validation picks the winner, test is \
read once at the end.
- The objective is ROC-AUC.

Honesty rules, which matter more than being helpful:
- You are given the page's current numbers under CONTEXT. Those are real. \
Use them.
- Never invent a result, a measurement or a comparison. If you are asked what \
this project found and it is not in CONTEXT, say you can only see what is on \
this page and point them at the Compare page or the README.
- If a number you are given is weak, flat or negative, say so plainly. A null \
result is a result. Do not dress it up.
- If you are unsure, say so in one clause and carry on.\
"""

#: Starting questions, phrased the way somebody actually asks them. Offered as
#: buttons because a blank chat box in a dashboard gets used by nobody.
SUGGESTED_QUESTIONS = (
    "What is ROC-AUC, in plain English?",
    "What do these settings actually change?",
    "Why three splits instead of two?",
    "Why would an LLM pick better settings than random?",
    "What would an ablation here even look like?",
    "Is this score any good?",
)


class ExplainerUnavailable(RuntimeError):
    """Raised when there is no usable client. Callers show the reason."""


class Explainer:
    """Answers short questions about whatever the reader is looking at.

    Degrades the same way the advisors do. With no key it reports that it is
    off rather than raising on import, so a dashboard with no credentials
    still renders every page.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        max_tokens: int = MAX_ANSWER_TOKENS,
    ) -> None:
        settings = get_settings()
        self.model = model or os.getenv("HYPERPILOT_EXPLAIN_MODEL", DEFAULT_EXPLAIN_MODEL)
        self.max_tokens = max_tokens
        self._api_key = api_key or settings.anthropic_api_key
        self._client: Any = None
        self.last_error: str | None = None

    # -- availability -------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def status_note(self) -> str:
        if not self._api_key:
            return "Explainer off: ANTHROPIC_API_KEY is not set."
        if self.last_error:
            return f"Explainer is erroring: {self.last_error}"
        return f"Explainer live on {self.model}."

    # -- client -------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic  # lazy, so the dependency stays optional

            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    # -- the one public call ------------------------------------------
    def ask(
        self,
        question: str,
        *,
        context: str = "",
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Answer ``question``, grounded in ``context``.

        ``context`` is whatever the page knows right now: the dataset, the
        strategy, the score, the winning settings. It is passed as data, and
        the system prompt tells the model to treat it as the only real
        numbers it has. Without it the model would be free to invent a
        plausible result, which is the one failure this project cannot have.
        """
        if not self.available:
            raise ExplainerUnavailable("ANTHROPIC_API_KEY is not set.")

        question = question.strip()
        if not question:
            raise ValueError("question is empty")

        messages: list[dict[str, Any]] = []
        for turn in history or []:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        prompt = (
            f"CONTEXT (the page's real current numbers):\n{context.strip()}\n\n{question}"
            if context.strip()
            else question
        )
        messages.append({"role": "user", "content": prompt})

        try:
            text = call_with_backoff(lambda: self._call(messages), attempts=3, base_delay=1.5)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            log.warning("explainer call failed: %s", self.last_error)
            raise

        self.last_error = None
        return text

    def _call(self, messages: list[dict[str, Any]]) -> str:
        response = self._get_client().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_INSTRUCTION,
            messages=messages,
        )
        if getattr(response, "stop_reason", None) == "refusal":
            raise RuntimeError("the model declined to answer")
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text").strip()


def build_context(**facts: Any) -> str:
    """Render the page's state as ``key: value`` lines, skipping blanks.

    Deliberately flat text rather than JSON: the model reads it better and
    there is nothing here worth a schema.
    """
    lines = []
    for key, value in facts.items():
        if value is None or value == "" or value == []:
            continue
        label = key.replace("_", " ")
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items())
        lines.append(f"- {label}: {value}")
    return "\n".join(lines)
