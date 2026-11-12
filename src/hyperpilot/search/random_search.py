"""Uniform random search -- the honest baseline every claim is measured against."""

from __future__ import annotations

from .base import Advisor, Suggestion


class RandomAdvisor(Advisor):
    name = "random"

    def suggest(self) -> Suggestion:
        return Suggestion(
            params=self.random_suggestion().params,
            source="random",
            rationale="Uniform draw from the search space.",
        )
