"""Shared chart + layout helpers for the Streamlit app.

The series palette is fixed and validated (see docs/UI_NOTES.md): colour is
assigned to a *strategy*, in slot order, and never cycled. A filter that hides
a strategy must not repaint the ones left on screen -- so the mapping lives here
as a constant rather than being derived from whatever happens to be plotted.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make `src/` importable whether or not the package was pip-installed.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import _secrets  # noqa: E402
import _theme  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

# Streamlit serves a file under pages/ directly when it is reached by its own
# URL, so main.py cannot be relied on to have run.
_secrets.bridge()

from hyperpilot.config import get_settings  # noqa: E402
from hyperpilot.models import PRIMARY_METRIC  # noqa: E402
from hyperpilot.store import get_store  # noqa: E402

# Streamlit Community Cloud reruns the page scripts on a push but keeps
# already-imported library modules in sys.modules, so for one deploy the new
# app code can be looking at the previous src/. A hard ImportError there takes
# the whole site down until somebody reboots it by hand. This symbol is a
# diagnostic caption; it is not worth a white screen.
try:
    from hyperpilot.store import last_mongo_error  # noqa: E402
except ImportError:  # pragma: no cover - only on a half-updated deploy

    def last_mongo_error() -> str | None:
        return None


# -- design tokens ---------------------------------------------------------
SURFACE = "#ffffff"
TEXT_PRIMARY = "#0f172a"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#94a3b8"
GRID = "#e2e8f0"

#: Categorical slots 1-4, in fixed order. Validated for the light surface.
STRATEGY_COLORS = {
    "random": "#94a3b8",  # baseline, deliberately recessive slate
    "optuna": "#eb6834",  # classical baseline, orange
    "claude": "#1e40af",  # default LLM advisor, deep blue
    "gemini": "#1baf7a",  # second LLM advisor, aqua
    "hybrid": "#d97706",  # LLM warm-start then TPE, amber
}
SERIES_1 = "#1e40af"


def page_setup(title: str, icon: str = "🛩️") -> None:
    """Per-page setup. The shell in ``main.py`` owns page config and the
    stylesheet; re-injecting the CSS here is cheap and keeps each page
    runnable on its own during development."""
    _theme.inject()


def sidebar_status() -> Any:
    """Show which backends are actually live. Honesty beats a green dot."""
    settings = get_settings()
    store = get_store(settings)
    with st.sidebar:
        st.caption("Backends")
        st.write(f"**Experiment store:** `{store.backend}`")
        if store.backend != "mongodb":
            # "local" has two very different causes with opposite fixes, and
            # the old copy assumed the first one: no URI (configure it), or a
            # URI that was refused (fix the cluster, usually its IP allowlist).
            reason = last_mongo_error()
            if not settings.mongodb_uri:
                st.caption("No `MONGODB_URI` set, so results are kept in a local file.")
            elif reason:
                st.caption(f"`MONGODB_URI` is set but the cluster refused the connection: {reason}")
            else:
                st.caption("`MONGODB_URI` is set but Mongo is switched off.")
        # Where champions live is worth stating next to where results live.
        # On free hosting the container's disk is wiped on restart, so a
        # filesystem registry quietly loses every model anybody shipped, and
        # a reader deserves to know that before they ship one.
        try:
            from hyperpilot.registry import Registry

            registry_backend = Registry().backend.name
        except Exception:  # pragma: no cover - a sick registry must not blank the page
            registry_backend = "unavailable"
        st.write(f"**Model registry:** `{registry_backend}`")
        if registry_backend == "filesystem" and store.backend == "mongodb":
            st.caption("Champions are on local disk, so they are lost when the app restarts.")

        default = settings.llm_provider
        if settings.use_claude:
            st.write(f"**Claude advisor:** live (`{settings.anthropic_model}`)")
        else:
            st.write("**Claude advisor:** not configured  \n_(set `ANTHROPIC_API_KEY`)_")
        if settings.use_gemini:
            st.write(f"**Gemini advisor:** live (`{settings.gemini_model}`)")
        else:
            st.write("**Gemini advisor:** not configured  \n_(set `GEMINI_API_KEY`)_")
        st.write(f"**Default LLM:** `{default}`")
        st.caption(f"Objective: {PRIMARY_METRIC} · promotion margin {settings.promotion_margin}")
    return store


# ---------------------------------------------------------------- explainer
#: One explainer per session. Building it is cheap, but a new client on every
#: rerun would also mean a new connection pool on every keystroke.
@st.cache_resource
def _explainer():
    from hyperpilot.explain import Explainer

    return Explainer()


def sidebar_explainer(context: str = "", *, key: str = "default") -> None:
    """A short Q&A panel in the sidebar, for readers with no background.

    Deliberately a sidebar and not a page. The questions it answers ("what is
    ROC-AUC", "what does this setting do") are asked *while* looking at a
    chart, and a reader who has to leave the chart to ask has already lost
    the thread.

    ``context`` is the page's current real numbers. Everything the panel says
    is grounded in it, and the system prompt forbids inventing a result that
    is not there, because a confident wrong number beside a real chart is
    worse than no panel at all.
    """
    from hyperpilot.explain import SUGGESTED_QUESTIONS

    explainer = _explainer()
    store_key = f"explain_log_{key}"
    log: list[dict[str, str]] = st.session_state.setdefault(store_key, [])

    with st.sidebar:
        st.divider()
        st.caption("Ask about this page")

        if not explainer.available:
            st.caption("Needs `ANTHROPIC_API_KEY`. Everything else on the page still works.")
            return

        pending = st.session_state.pop(f"explain_pending_{key}", None)

        with st.expander("Suggested questions", expanded=not log):
            for i, question in enumerate(SUGGESTED_QUESTIONS):
                if st.button(question, key=f"sq_{key}_{i}", width="stretch"):
                    pending = question

        typed = st.chat_input("Ask anything", key=f"chat_{key}")
        if typed:
            pending = typed

        if pending:
            log.append({"role": "user", "content": pending})
            try:
                answer = explainer.ask(pending, context=context, history=log[:-1][-6:])
            except Exception as exc:  # degrade, never crash the page
                answer = f"Could not reach the explainer. {type(exc).__name__}: {exc}"
            log.append({"role": "assistant", "content": answer})
            st.session_state[store_key] = log
            st.rerun()

        # Newest exchange first: in a narrow column the latest answer should
        # not be below a scroll of history.
        for turn in reversed(log[-8:]):
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])

        if log and st.button("Clear", key=f"clear_{key}", width="stretch"):
            st.session_state[store_key] = []
            st.rerun()


def _base_layout(fig, *, height: int = 420, y_title: str = "", x_title: str = ""):
    """Recessive axes and grid, one y-axis, legend above the plot."""
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=96, t=48, b=48),
        font=dict(color=TEXT_SECONDARY, size=13),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_SECONDARY),
        ),
    )
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(color=TEXT_MUTED)),
        showgrid=False,
        zeroline=False,
        linecolor=GRID,
        ticks="outside",
        tickcolor=GRID,
        tickfont=dict(color=TEXT_MUTED),
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(color=TEXT_MUTED)),
        gridcolor=GRID,
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=TEXT_MUTED),
    )
    return fig


def convergence_chart(curves: dict[str, list[float]], *, metric: str = PRIMARY_METRIC):
    """Best-score-so-far per trial, one line per strategy.

    Direct end-labels as well as a legend: two of the four series sit below 3:1
    against the surface, so identity must not rest on colour alone.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, curve in curves.items():
        colour = STRATEGY_COLORS.get(name, SERIES_1)
        x = list(range(1, len(curve) + 1))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=curve,
                name=name,
                mode="lines+markers",
                line=dict(color=colour, width=2, shape="hv"),
                marker=dict(color=colour, size=8, line=dict(color=SURFACE, width=2)),
                hovertemplate=f"<b>{name}</b><br>trial %{{x}}<br>{metric} %{{y:.4f}}<extra></extra>",
            )
        )
        if curve:
            fig.add_annotation(
                x=x[-1],
                y=curve[-1],
                text=f" {name} {curve[-1]:.4f}",
                showarrow=False,
                xanchor="left",
                font=dict(color=TEXT_SECONDARY, size=12),
            )
    return _base_layout(fig, y_title=f"best {metric} so far", x_title="trial")


def trial_scatter(trials: pd.DataFrame, *, metric: str = PRIMARY_METRIC):
    """Per-trial score for a single study, with the winner ringed and labelled."""
    import plotly.graph_objects as go

    done = trials[trials["score"].notna()]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=done["trial_number"],
            y=done["score"],
            mode="markers",
            name="trial",
            marker=dict(color=SERIES_1, size=10, line=dict(color=SURFACE, width=2)),
            customdata=done[["source"]].to_numpy(),
            hovertemplate=f"trial %{{x}}<br>{metric} %{{y:.4f}}<br>proposed by %{{customdata[0]}}<extra></extra>",
        )
    )
    if not done.empty:
        best = done.loc[done["score"].idxmax()]
        fig.add_annotation(
            x=best["trial_number"],
            y=best["score"],
            text=f"best {best['score']:.4f}",
            showarrow=True,
            arrowhead=0,
            arrowcolor=TEXT_MUTED,
            ax=0,
            ay=-32,
            font=dict(color=TEXT_PRIMARY, size=12),
        )
    failed = trials[trials["score"].isna()]
    if not failed.empty:
        fig.add_trace(
            go.Scatter(
                x=failed["trial_number"],
                y=[done["score"].min() if not done.empty else 0] * len(failed),
                mode="markers",
                name="failed",
                marker=dict(color=TEXT_MUTED, size=9, symbol="x"),
                hovertemplate="trial %{x} failed<extra></extra>",
            )
        )
    return _base_layout(fig, height=360, y_title=metric, x_title="trial")


def trials_table(trials: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten trial records into the table view that backs every chart."""
    rows = []
    for t in trials:
        row = {
            "trial": t.get("trial_number"),
            "score": t.get("score"),
            "std": t.get("score_std"),
            "source": t.get("source"),
            "seconds": t.get("duration_s"),
            "status": t.get("status"),
        }
        for k, v in (t.get("params") or {}).items():
            row[f"p:{k}"] = v
        row["rationale"] = t.get("rationale", "")
        rows.append(row)
    return pd.DataFrame(rows)


# -- what a run is about to cost -------------------------------------------
#: Families whose fit time climbs steeply with row count. Not a benchmark,
#: just the two that dominate a run and will throttle a free-tier container
#: on their own. An SVM's cost grows faster than the number of rows; the MLP
#: makes many passes over all of them.
SLOW_MODELS = {
    "svm": "an SVM's cost grows faster than the row count",
    "mlp": "a neural net makes many passes over every row",
}

#: Above this many fits, a free-tier container is in throttling territory.
#: Chosen to sit above the shipped defaults and below the combinations that
#: actually got the app capped.
HEAVY_FITS = 60


def fit_count(*, n_trials: int, folds: int, n_strategies: int = 1) -> int:
    """How many models a run will really train.

    The number people underestimate. Cross-validation means each attempt is
    ``folds`` separate fits, and the compare page multiplies that again by the
    number of strategies. Twelve attempts is not twelve models.
    """
    return n_trials * folds * max(n_strategies, 1)


def cost_note(
    *,
    n_trials: int,
    folds: int,
    model: str,
    dataset: str | None = None,
    n_strategies: int = 1,
) -> None:
    """Say what the run will cost before it is started, and warn if it is a lot.

    This exists because the app is deployed on a free tier that throttles CPU,
    and the expensive combinations are not obvious from the controls: the cost
    is a product of four separate numbers, three of which are tucked behind an
    Advanced expander.
    """
    # Same half-updated-deploy hazard as last_mongo_error above: the page
    # scripts are rerun on a push while hyperpilot.* stays in sys.modules, so
    # for one deploy these names may not exist yet. A caption is not worth a
    # white screen, so the run cost is still shown, just without row counts.
    try:
        from hyperpilot.data import DEFAULT_MAX_ROWS, dataset_rows
    except ImportError:  # pragma: no cover - only on a half-updated deploy
        DEFAULT_MAX_ROWS = 0

        def dataset_rows(name: str) -> int | None:
            return None

    fits = fit_count(n_trials=n_trials, folds=folds, n_strategies=n_strategies)
    rows = dataset_rows(dataset) if dataset else None
    trained_on = min(rows, DEFAULT_MAX_ROWS) if rows else None

    detail = f"{fits} models to train ({n_trials} attempts x {folds} folds"
    if n_strategies > 1:
        detail += f" x {n_strategies} strategies"
    detail += ")"
    if trained_on:
        detail += f", on {trained_on:,} rows"
        if rows and rows > DEFAULT_MAX_ROWS:
            detail += f" (subsampled from {rows:,})"
    st.caption(detail + ".")

    reasons = []
    if fits > HEAVY_FITS:
        reasons.append(f"{fits} fits is a lot for a shared free-tier container")
    if model in SLOW_MODELS and (trained_on or 0) > 5000:
        reasons.append(SLOW_MODELS[model])
    if reasons:
        st.warning(
            "Heavy run: " + ", and ".join(reasons) + ". It will finish, but it may be "
            "slow enough that the page times out. Fewer attempts, fewer folds or a "
            "smaller dataset all help. For a real experiment, run it locally instead."
        )


# -- saying what a page is doing, in words ---------------------------------
def what_happens(*paragraphs: str, label: str = "What is this page doing?") -> None:
    """A plain-words account of the page, folded away by default.

    Folded rather than printed because the page has to stay calm for someone
    who already knows. Present rather than left to a README because most
    people reading this have never tuned a model and will not go looking.

    Written for a reader with no background at all: no term is used before it
    is explained, and nothing here is a number, because numbers on a quiet
    page are the thing that makes people stop trusting it.
    """
    with st.expander(label):
        for paragraph in paragraphs:
            st.markdown(paragraph)
