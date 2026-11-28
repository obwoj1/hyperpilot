"""Upload a table, watch it get tuned.

Every other page runs on datasets we chose. This one runs on whatever the
visitor brings, which is the only honest demonstration that the thing works on
something we did not pick in advance.

The tuning is deliberately shown trial by trial rather than behind a spinner.
Watching the best-so-far line step up, stall, and step up again *is* the
explanation of what hyperparameter search is, and it needs no vocabulary.
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st
from _theme import hero, verdict

from _shared import SERIES_1, STRATEGY_COLORS, SURFACE, TEXT_MUTED, TEXT_SECONDARY, page_setup, sidebar_status

from hyperpilot.data import MIN_UPLOAD_ROWS, dataset_from_frame, describe_upload, target_candidates
from hyperpilot.optimize import run_study
from hyperpilot.spaces import MODEL_NAMES

#: The objective's name as a human writes it. PRIMARY_METRIC is "roc_auc",
#: which is a dict key, not something to print at 32px.
METRIC_LABEL = "ROC-AUC"

FRIENDLY = {
    "random": "Random guessing",
    "optuna": "Statistical search",
    "claude": "AI advisor (Claude)",
    "gemini": "AI advisor (Gemini)",
    "hybrid": "AI, then statistics",
}

page_setup("Your own data", "📤")
store = sidebar_status()

hero(
    "Bring your <em>own</em> table.",
    "Upload a spreadsheet, pick the column you want predicted, and watch the search happen.",
)


# ---------------------------------------------------------------- 1. upload
uploaded = st.file_uploader(
    "Your data file",
    type=["csv"],
    help=f"A CSV with one row per example and at least {MIN_UPLOAD_ROWS} rows. "
    "One column holds the answer you want predicted; the rest are what it learns from.",
)

if uploaded is None:
    st.caption("No file yet. The answer column needs exactly two possible values, like yes/no, 0/1 or pass/fail.")
    st.stop()

try:
    raw = uploaded.getvalue()
    df = pd.read_csv(io.BytesIO(raw))
except Exception as exc:
    st.error(f"That file could not be read as a CSV. {type(exc).__name__}: {exc}")
    st.stop()

if df.empty:
    st.error("That file has no rows in it.")
    st.stop()

st.success(f"Read **{len(df):,} rows** and **{df.shape[1]} columns** from `{uploaded.name}`.")
with st.expander("Look at the first few rows"):
    st.dataframe(df.head(10), width="stretch")


# ------------------------------------------------------- 2. pick the target
candidates = target_candidates(df)
if not candidates:
    st.error(
        "No column in this file has exactly two different values, so there is "
        "nothing here to predict two ways. This tool does yes/no questions."
    )
    st.stop()

panel = st.container(border=True)
left, right = panel.columns(2)
target = left.selectbox(
    "Which column is the answer?",
    candidates,
    help="The thing you want predicted. Everything else becomes a clue.",
)

report = describe_upload(df, target)
labels = report["labels"]

positive = right.selectbox(
    'Which value counts as "yes"?',
    labels,
    index=len(labels) - 1 if labels else 0,
    help="The outcome you care about catching. The score measures how well it is ranked above the other one.",
)

for message in report["errors"]:
    st.error(message)
for message in report["warnings"]:
    st.warning(message)

if report["errors"]:
    st.stop()


# ------------------------------------------------------------ 3. the search
controls = st.container(border=True)
c1, c2, c3 = controls.columns([1.4, 1, 1])
strategy = c1.selectbox(
    "Who picks the settings?",
    ["claude", "optuna", "random", "hybrid", "gemini"],
    format_func=lambda k: FRIENDLY.get(k, k),
)
n_trials = c2.slider("How many attempts", 4, 30, 12)
with c3, st.expander("Advanced"):
    model = st.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
    seed = st.number_input("Seed", value=472, step=1)

go_button = st.button("Tune it", type="primary", width="stretch")


def live_chart(scores: list[float], sources: list[str]):
    """Per-attempt score as points, best-so-far as a step line.

    Points are coloured by who proposed them, so a fallback to a random draw is
    visible on the chart rather than buried in a stats dict.
    """
    import plotly.graph_objects as go

    best, running = [], None
    for s in scores:
        if s is not None and (running is None or s > running):
            running = s
        best.append(running)

    x = list(range(1, len(scores) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=best,
            mode="lines",
            name="best so far",
            line=dict(color=SERIES_1, width=3, shape="hv"),
            hovertemplate=f"best after %{{x}}: {METRIC_LABEL} %{{y:.4f}}<extra></extra>",
        )
    )
    fallback = ["fallback" in (s or "") for s in sources]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=scores,
            mode="markers",
            name="each attempt",
            marker=dict(
                color=[TEXT_MUTED if f else STRATEGY_COLORS.get(strategy, SERIES_1) for f in fallback],
                size=9,
                line=dict(color=SURFACE, width=2),
            ),
            hovertemplate=f"attempt %{{x}}: {METRIC_LABEL} %{{y:.4f}}<extra></extra>",
        )
    )
    fig.update_layout(
        height=380,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=24, t=32, b=48),
        font=dict(color=TEXT_SECONDARY, size=13),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title="attempt", gridcolor="#e2e8f0", zeroline=False, dtick=1),
        yaxis=dict(title=METRIC_LABEL, gridcolor="#e2e8f0", zeroline=False),
    )
    return fig


if go_button:
    try:
        dataset = dataset_from_frame(
            df, target=target, positive_label=positive, name=uploaded.name.rsplit(".", 1)[0], seed=int(seed)
        )
    except Exception as exc:
        st.error(f"That table could not be prepared for training. {exc}")
        st.stop()

    st.caption(
        f"Split three ways: **{len(dataset.X_train):,}** rows to search on, "
        f"**{len(dataset.X_val):,}** to check the winner, "
        f"**{len(dataset.X_test):,}** held back and read once."
    )

    headline = st.empty()
    chart_slot = st.empty()
    status = st.empty()
    bar = st.progress(0.0)

    scores: list[float] = []
    sources: list[str] = []

    def on_trial(record: dict) -> None:
        scores.append(record.get("score"))
        sources.append(record.get("source", ""))
        n = len(scores)
        done = [s for s in scores if s is not None]
        best = max(done) if done else None

        with headline.container():
            m1, m2, m3 = st.columns(3)
            m1.metric("Attempt", f"{n} of {n_trials}")
            m2.metric(f"Best {METRIC_LABEL}", f"{best:.4f}" if best else "-")
            m3.metric("Just scored", f"{record['score']:.4f}" if record.get("score") else "failed")

        chart_slot.plotly_chart(live_chart(scores, sources), width="stretch", key=f"live-{n}")

        who = record.get("source", "")
        tried = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record["params"].items())
        note = "random draw (the advisor could not be reached)" if "fallback" in who else f"proposed by {who}"
        status.caption(f"**Attempt {n}** · {note} · `{tried}`")
        bar.progress(n / n_trials)

    with st.spinner("Tuning..."):
        result = run_study(
            dataset=dataset,
            model=model,
            strategy=strategy,
            n_trials=n_trials,
            seed=int(seed),
            store=store,
            tags=["upload"],
            notes=f"uploaded file: {uploaded.name}",
            progress=on_trial,
        )

    bar.empty()
    status.empty()
    st.session_state["upload_result"] = result


result = st.session_state.get("upload_result")

if result and result.best_score:
    first = next((t["score"] for t in result.trials if t.get("score")), None)
    gain = result.best_score - first if first else 0.0
    stats = result.advisor_stats or {}
    fell_back = stats.get("fallback_random", 0)

    verdict(
        f"{result.best_score:.4f} {METRIC_LABEL}.",
        f"Started at <b>{first:.4f}</b> on the first attempt and finished at "
        f"<b>{result.best_score:.4f}</b>, a gain of <b>{gain:+.4f}</b> from changing nothing "
        "but the settings. Same data, same model, same amount of training."
        if first
        else "The search completed.",
        flat=gain <= 0,
    )

    if fell_back:
        st.warning(
            f"{fell_back} of {len(result.trials)} attempts were random draws because the "
            "advisor could not be reached, and are labelled as such. They are not "
            "evidence about the AI."
        )

    a, b = st.columns(2)
    with a:
        st.subheader("The settings it landed on")
        st.json(result.best_params)
    with b:
        st.subheader("Scored on data it never saw")
        pretty = {"roc_auc": METRIC_LABEL, "f1": "F1", "log_loss": "Log loss", "accuracy": "Accuracy"}
        rows = [
            {
                "metric": pretty.get(k, k),
                "validation": result.val_metrics.get(k),
                "test": result.test_metrics.get(k),
            }
            for k in sorted(set(result.val_metrics) | set(result.test_metrics))
            if isinstance(result.val_metrics.get(k), (int, float))
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.caption(
        "Validation is what the promotion gate reads. Test is read once, for reporting, "
        "and never influences a decision. That separation is what makes the test number honest."
    )
