"""Prompt construction for the Gemini advisor.

Split out so the prompt is reviewable, diffable and testable on its own --
the prompt is the actual contribution here, so it belongs under version
control like any other source file.
"""

from __future__ import annotations

import json
from typing import Any

from ..spaces import Space, describe_space

SYSTEM_INSTRUCTION = """\
You are a hyperparameter optimization advisor embedded in an automated ML \
pipeline. You propose concrete configurations for a scikit-learn model and \
nothing else.

Rules you must follow:
1. Reply with JSON only -- no prose, no markdown fences.
2. Every value must lie inside the declared bounds and use the declared type.
3. Never repeat a configuration that already appears in the history.
4. Early on, spread proposals out to cover the space. Once there are strong \
results, refine around them but keep at least one exploratory proposal.
5. Prefer configurations whose cross-validation score is both high and stable \
(low fold-to-fold standard deviation).
"""

RESPONSE_SCHEMA_HINT = """\
Reply with exactly this JSON shape:

{"proposals": [{"params": {<param>: <value>, ...}, "rationale": "<= 30 words"}]}
"""


def _format_history(history: list[dict[str, Any]], *, top: int = 8, recent: int = 5) -> str:
    if not history:
        return "No trials have been run yet. This is the first proposal."

    scored = [t for t in history if t.get("score") is not None]
    best = sorted(scored, key=lambda t: t["score"], reverse=True)[:top]
    tail = history[-recent:]

    def row(t: dict[str, Any]) -> str:
        score = t.get("score")
        score_txt = "failed" if score is None else f"{score:.4f}"
        std = t.get("score_std")
        std_txt = f" +/-{std:.4f}" if isinstance(std, (int, float)) else ""
        params = json.dumps(t.get("params", {}), default=str)
        return f"  #{t.get('trial_number', '?')} score={score_txt}{std_txt} params={params}"

    lines = [f"Best {len(best)} of {len(history)} trials so far (higher is better):"]
    lines += [row(t) for t in best]
    lines.append("Most recent trials:")
    lines += [row(t) for t in tail]
    return "\n".join(lines)


def build_prompt(
    *,
    model_name: str,
    space: Space,
    dataset_summary: dict[str, Any],
    metric: str,
    history: list[dict[str, Any]],
    n_proposals: int,
    budget_remaining: int,
) -> str:
    """Assemble the user-turn prompt for one advisor call."""
    return f"""\
## Task
Propose {n_proposals} new hyperparameter configuration(s) for a `{model_name}` \
classifier. The objective is to maximize {metric}, measured by stratified \
cross-validation on the training split.

## Dataset
{json.dumps(dataset_summary, indent=2, default=str)}

## Search space
{describe_space(space)}

## History
{_format_history(history)}

## Budget
{budget_remaining} trial(s) remain in this study. Spend them well: with a large \
remaining budget, explore; with a small one, exploit the best region found.

## Output
{RESPONSE_SCHEMA_HINT}
Return exactly {n_proposals} proposal(s).
"""
