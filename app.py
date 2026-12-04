"""
Block 4 – The reviewer's desk (Streamlit).

The AI drafts, a human decides — and every decision is logged.

Run (Docker DB must be running):
    uv run streamlit run app.py
"""

import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command
from psycopg.types.json import Jsonb

from qualiagent.graph import LLM_PROVIDER, allowed_categories, build_graph
from qualiagent.index import connect

st.set_page_config(page_title="QualiAgent", page_icon="🔧", layout="wide")

MAKES = {"Any make": None, "BMW": "BMW", "TOYOTA": "TOYOTA", "HONDA": "HONDA"}
DECISIONS = {"✅ Approve": "approve", "✏️ Edit": "edit", "❌ Reject": "reject"}


# ── Things that must survive Streamlit's reruns ───────────────────────────
@st.cache_resource
def get_graph():
    """Built ONCE. Its checkpointer holds the paused case files between clicks."""
    return build_graph(human_in_loop=True)


@st.cache_resource
def ensure_reviews_table() -> bool:
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id              SERIAL PRIMARY KEY,
                created_at      TIMESTAMPTZ DEFAULT now(),
                complaint       TEXT,
                make            TEXT,
                agent_analysis  JSONB,
                critique        JSONB,
                retries         INT,
                decision        TEXT,
                final_category  TEXT,
                final_recalls   TEXT[],
                note            TEXT
            )
        """)
    return True


@st.cache_data
def load_exam() -> pd.DataFrame:
    return pd.read_parquet("data/processed/eval_set.parquet")


def save_review(case: dict, d: dict) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO reviews (complaint, make, agent_analysis, critique, retries,
                                    decision, final_category, final_recalls, note)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (case["complaint"], case["make"], Jsonb(case["payload"]["analysis"]),
             Jsonb(case["payload"]["critique"]), case["retries"], d["action"],
             d["final_category"], d["final_recalls"], d["note"]),
        )


def load_reviews() -> pd.DataFrame:
    with connect() as conn:
        rows = conn.execute("""
            SELECT created_at, make, decision,
                   agent_analysis->>'defect_category' AS agent_category,
                   final_category, note
            FROM reviews ORDER BY id DESC LIMIT 20
        """).fetchall()
    return pd.DataFrame(rows, columns=["time", "make", "decision",
                                       "agent category", "final category", "note"])


ensure_reviews_table()

# ── Header ────────────────────────────────────────────────────────────────
st.title("🔧 QualiAgent")
st.caption("Agentic complaint triage for vehicle quality — the AI drafts, a human decides.")
with st.sidebar:
    st.markdown("### How it works")
    st.markdown("1. 🔎 **Retrieve** similar complaints & recalls (pgvector)\n"
                "2. 🧑‍💼 **Analyze** with an LLM into a fixed form\n"
                "3. ✅ **Critic** checks every cited ID exists\n"
                "4. 👔 **You** approve, edit or reject")
    st.caption(f"LLM provider: `{LLM_PROVIDER}`")

# ── 1. Complaint ──────────────────────────────────────────────────────────
st.subheader("1 · Complaint")
source = st.radio("Source", ["Pick from test set", "Write my own"], horizontal=True)

if source == "Pick from test set":
    exam = load_exam()
    idx = st.selectbox(
        "Test complaint (held out — the agent has never seen these)",
        exam.index,
        format_func=lambda i: f"{exam.at[i, 'make']} {exam.at[i, 'model']} "
                              f"{exam.at[i, 'year']} — {exam.at[i, 'summary'][:90]}…",
    )
    row = exam.loc[idx]
    complaint, make = row["summary"], row["make"]
    st.text_area("Complaint text", complaint, height=140, disabled=True)
    with st.expander("🎯 Ground truth (hidden from the agent)"):
        st.write(", ".join(row["components"]))
else:
    complaint = st.text_area("Complaint text", height=140,
                             placeholder="e.g. The brake pedal went soft and the car took longer to stop…")
    make = MAKES[st.selectbox("Make", list(MAKES))]

if st.button("🔍 Analyze", type="primary", disabled=not complaint.strip()):
    thread_id = str(uuid.uuid4())  # one case file per analysis
    with st.spinner("Agent working: retrieve → analyze → critic … (10–40 s with a local LLM)"):
        out = get_graph().invoke({"complaint": complaint, "make": make},
                                 {"configurable": {"thread_id": thread_id}})
    st.session_state.case = {
        "thread_id": thread_id, "complaint": complaint, "make": make,
        "payload": out["__interrupt__"][0].value, "retries": out.get("retries", 0),
    }
    st.session_state.saved = None

# ── 2. Agent analysis ─────────────────────────────────────────────────────
case = st.session_state.get("case")
if case:
    a = case["payload"]["analysis"]
    critique = case["payload"]["critique"]
    evidence = case["payload"]["retrieved"]

    st.divider()
    st.subheader("2 · Agent analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Defect category", a["defect_category"])
    c2.metric("Confidence", a["confidence"])
    c3.metric("Sent back by critic", case["retries"])
    st.markdown(f"**Matching recalls:** {', '.join(a['matching_recalls']) or '—'}")
    st.markdown(f"**Root-cause hypothesis:** {a['root_cause_hypothesis']}")

    if critique:
        st.warning("**Critic flagged:**\n\n- " + "\n- ".join(critique))
    else:
        st.success("Critic: all checks passed — every cited ID exists in the evidence.")

    with st.expander("📎 Evidence the agent saw"):
        cited = set(a["evidence_ids"]) | set(a["matching_recalls"])
        st.markdown("**Similar past complaints**")
        for c in evidence["complaints"]:
            tag = " · ✅ **cited**" if c["id"] in cited else ""
            st.markdown(f"- `{c['id']}` {c['model']} {c['year']} · {', '.join(c['components'])} "
                        f"· similarity {c['similarity']:.2f}{tag}\n\n  > {c['summary'][:300]}…")
        st.markdown("**Recalls**")
        for r in evidence["recalls"]:
            tag = " · ✅ **cited**" if r["id"] in cited else ""
            st.markdown(f"- `{r['id']}` · {', '.join(r['components'])} "
                        f"· similarity {r['similarity']:.2f}{tag}\n\n"
                        f"  > {r['summary'][:250]}…\n\n  > **Remedy:** {r['remedy'][:200]}…")

    # ── 3. Human review ───────────────────────────────────────────────────
    st.divider()
    st.subheader("3 · Your review")
    if st.session_state.get("saved"):
        st.success(f"Review saved: **{st.session_state.saved}**. Pick another complaint above.")
    else:
        choice = DECISIONS[st.radio("Decision", list(DECISIONS), horizontal=True)]
        final_cat, final_recalls = a["defect_category"], list(a["matching_recalls"])

        if choice == "edit":
            cats = list(allowed_categories())
            final_cat = st.selectbox(
                "Correct category", cats,
                index=cats.index(a["defect_category"]) if a["defect_category"] in cats else 0,
            )
            recall_ids = [r["id"] for r in evidence["recalls"]]
            final_recalls = st.multiselect(
                "Correct recalls", recall_ids,
                default=[x for x in a["matching_recalls"] if x in recall_ids],
            )
        note = st.text_input("Note (optional)")

        if st.button("Submit review"):
            decision = {
                "action": choice,
                "final_category": None if choice == "reject" else final_cat,
                "final_recalls": [] if choice == "reject" else final_recalls,
                "note": note,
            }
            # Resume the paused graph with the human's decision
            get_graph().invoke(Command(resume=decision),
                               {"configurable": {"thread_id": case["thread_id"]}})
            save_review(case, decision)
            st.session_state.saved = choice
            st.rerun()

# ── 📊 Review log (monitoring) ────────────────────────────────────────────
st.divider()
st.subheader("📊 Review log")
log = load_reviews()
if log.empty:
    st.caption("No reviews yet.")
else:
    m1, m2, m3 = st.columns(3)
    m1.metric("Reviews", len(log))
    m2.metric("Approved as-is", f"{(log['decision'] == 'approve').mean():.0%}")
    m3.metric("Corrected by human", f"{(log['decision'] == 'edit').mean():.0%}")
    st.dataframe(log, use_container_width=True, hide_index=True)