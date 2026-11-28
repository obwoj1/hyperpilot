"""The deployment side: who is champion, why, and how to undo it."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero

from _shared import page_setup, sidebar_status

from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.registry import Registry

page_setup("Registry", "🚦")
store = sidebar_status()
registry = Registry()

hero(
    "A model ships only if it <em>earns</em> it.",
    "A new model replaces the current one only by beating it on data neither has seen, by a real "
    "margin. Losers are archived rather than deleted, and any promotion can be undone in one click.",
)

keys = registry.keys()
if not keys:
    st.info("Nothing here yet. Run a study and press **Submit**.")
    st.stop()

key = st.selectbox("Registry key", keys)
champ = registry.champion(key)

if champ is None:
    st.warning(f"`{key}` has archived versions but no champion pointer.")
else:
    cols = st.columns(4)
    cols[0].metric("champion version", champ["version"])
    cols[1].metric(f"validation {PRIMARY_METRIC}", f"{champ['val_metrics'][PRIMARY_METRIC]:.4f}")
    cols[2].metric(f"test {PRIMARY_METRIC}", f"{champ['test_metrics'][PRIMARY_METRIC]:.4f}")
    cols[3].metric("registered", champ.get("registered_at", "-"))
    with st.expander("Champion configuration"):
        st.json(champ.get("params", {}))
        st.caption(f"from study `{champ.get('study_id')}`")

st.divider()
st.subheader("Version history")
history = registry.history(key)
if history:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "version": h.get("version"),
                    "decision": h.get("decision"),
                    f"validation {PRIMARY_METRIC}": (h.get("val_metrics") or {}).get(PRIMARY_METRIC),
                    f"test {PRIMARY_METRIC}": (h.get("test_metrics") or {}).get(PRIMARY_METRIC),
                    "registered": h.get("registered_at"),
                    "study_id": h.get("study_id"),
                }
                for h in reversed(history)
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Rollback")
promoted = [h["version"] for h in history if h.get("decision") == "promoted"]
if len(promoted) < 2:
    st.caption("Needs at least two promoted versions before there is anything to roll back to.")
else:
    target = st.selectbox("Roll back to", [v for v in reversed(promoted) if v != (champ or {}).get("version")])
    reason = st.text_input("Reason (recorded in the deployment log)", "Performance regression in production.")
    if st.button("Roll back", type="primary"):
        decision = registry.rollback(key, to_version=target, store=store, reason=reason)
        st.success(f"Champion is now `{decision.version}`.")
        st.rerun()

st.divider()
st.subheader("Deployment log")
deployments = store.list_deployments(limit=100)
if deployments:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "when": d.get("decided_at"),
                    "action": d.get("action"),
                    "key": d.get("key"),
                    "version": d.get("version"),
                    "candidate": d.get("candidate_score"),
                    "champion": d.get("champion_score"),
                    "reason": d.get("reason"),
                }
                for d in deployments
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.caption("No deployment decisions recorded yet.")
