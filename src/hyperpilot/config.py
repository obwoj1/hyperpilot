"""Central configuration, loaded from environment variables with safe defaults.

Nothing here is required to run the project: with no .env file at all,
HyperPilot falls back to the local JSONL store and the offline advisors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional, only needed for local .env convenience
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings for a HyperPilot process."""

    # --- persistence -------------------------------------------------
    mongodb_uri: str | None = field(default_factory=lambda: os.getenv("MONGODB_URI"))
    mongodb_db: str = field(default_factory=lambda: os.getenv("MONGODB_DB", "hyperpilot"))
    local_store_dir: Path = field(
        default_factory=lambda: Path(os.getenv("HYPERPILOT_STORE_DIR", str(REPO_ROOT / "artifacts" / "store")))
    )

    # --- model registry ----------------------------------------------
    registry_dir: Path = field(
        default_factory=lambda: Path(os.getenv("HYPERPILOT_REGISTRY_DIR", str(REPO_ROOT / "artifacts" / "registry")))
    )
    # A candidate must beat the champion by at least this much to be promoted.
    promotion_margin: float = field(default_factory=lambda: float(os.getenv("HYPERPILOT_PROMOTION_MARGIN", "0.002")))

    # --- Gemini advisor ----------------------------------------------
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
    gemini_enabled: bool = field(default_factory=lambda: _env_flag("HYPERPILOT_GEMINI_ENABLED", True))

    # --- Claude advisor ----------------------------------------------
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"))
    anthropic_effort: str = field(default_factory=lambda: os.getenv("ANTHROPIC_EFFORT", "medium"))
    anthropic_enabled: bool = field(default_factory=lambda: _env_flag("HYPERPILOT_CLAUDE_ENABLED", True))

    # Which LLM the ``llm`` and ``hybrid`` strategies use.
    llm_provider: str = field(default_factory=lambda: os.getenv("HYPERPILOT_LLM_PROVIDER", "claude"))

    # --- experiment defaults -----------------------------------------
    random_seed: int = field(default_factory=lambda: int(os.getenv("HYPERPILOT_SEED", "472")))
    cv_folds: int = field(default_factory=lambda: int(os.getenv("HYPERPILOT_CV_FOLDS", "3")))

    @property
    def use_mongo(self) -> bool:
        return bool(self.mongodb_uri)

    @property
    def use_gemini(self) -> bool:
        return bool(self.gemini_api_key) and self.gemini_enabled

    @property
    def use_claude(self) -> bool:
        return bool(self.anthropic_api_key) and self.anthropic_enabled

    @property
    def use_llm(self) -> bool:
        """True when the configured LLM provider has a usable key."""
        return self.use_claude if self.llm_provider == "claude" else self.use_gemini


def get_settings() -> Settings:
    """Build a Settings object from the current environment."""
    return Settings()
