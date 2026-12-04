"""
Block 3 – The agent (LangGraph).

  retrieve → analyze → critic ──(problems + retries left)──→ analyze
                          └────(ok, or out of retries)────→ human_review (PAUSE) → END

Run the demo:
    uv run python -m qualiagent.graph
"""

import json
import os
import uuid
from functools import lru_cache
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from qualiagent.index import connect
from qualiagent.search import search

load_dotenv()

MAX_RETRIES = 2
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")   # "ollama" (offline) or "openai"


# ── 1. The form the analyst must fill in ──────────────────────────────────
class Analysis(BaseModel):
    defect_category: str = Field(
        description="Exactly ONE category copied from the ALLOWED CATEGORIES list."
    )
    matching_recalls: list[str] = Field(
        default_factory=list,
        description="Recall IDs from the RECALLS list that describe the same defect. Empty list if none fits.",
    )
    root_cause_hypothesis: str = Field(
        description="1-2 sentences: the most likely technical cause, based on the evidence."
    )
    confidence: Literal["low", "medium", "high"]
    evidence_ids: list[str] = Field(
        description="IDs of the complaints/recalls you relied on, copied exactly (numbers only, no 'ID' prefix)."
    )


# ── 2. What travels between the steps ─────────────────────────────────────
class State(TypedDict, total=False):
    complaint: str          # the new complaint text
    make: str | None        # optional filter, e.g. "BMW"
    retrieved: dict         # what the librarian found
    analysis: dict          # the analyst's filled-in form
    critique: list[str]     # problems found by the critic (empty = OK)
    retries: int            # how many times the form was sent back
    human_decision: dict    # what the human reviewer decided


# ── Helpers ───────────────────────────────────────────────────────────────
@lru_cache
def get_llm():
    """The analyst's brain. with_structured_output forces it to fill in the Analysis form."""
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    else:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), temperature=0)
    return llm.with_structured_output(Analysis, method="json_schema")


@lru_cache
def allowed_categories() -> tuple[str, ...]:
    """All real component categories that exist in our data (from the database)."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT unnest(components) FROM complaints ORDER BY 1"
        ).fetchall()
    return tuple(r[0] for r in rows)


SYSTEM_PROMPT = """You are an assistant for vehicle quality engineers.
Triage a NEW customer complaint using ONLY the evidence provided.

Rules:
- defect_category: pick exactly ONE from ALLOWED CATEGORIES, copied exactly.
- matching_recalls: only recall IDs listed under RECALLS that describe the same defect. [] if none fits.
- evidence_ids: the IDs you actually relied on, copied exactly as shown after 'ID' or 'RECALL'.
- Never invent IDs. If the evidence is weak, say so and use confidence "low"."""


def format_evidence(retrieved: dict) -> str:
    lines = ["SIMILAR PAST COMPLAINTS:"]
    for c in retrieved["complaints"]:
        lines.append(
            f"- ID {c['id']} | {c['model']} {c['year']} | parts: {', '.join(c['components'])} "
            f"| {c['summary'][:400]}"
        )
    lines.append("\nRECALLS:")
    for r in retrieved["recalls"]:
        lines.append(
            f"- RECALL {r['id']} | parts: {', '.join(r['components'])} "
            f"| {r['summary'][:300]} Consequence: {r['consequence'][:200]}"
        )
    return "\n".join(lines)


def build_user_prompt(state: State) -> str:
    prompt = (
        f"ALLOWED CATEGORIES: {', '.join(allowed_categories())}\n\n"
        f"NEW COMPLAINT:\n{state['complaint']}\n\n"
        f"{format_evidence(state['retrieved'])}"
    )
    if state.get("critique"):  # retry → tell the analyst what to fix
        prompt += "\n\nYOUR PREVIOUS ANSWER HAD THESE PROBLEMS — FIX THEM:\n- " + \
                  "\n- ".join(state["critique"])
    return prompt


# ── 3. The four steps (nodes) ─────────────────────────────────────────────
def retrieve(state: State) -> dict:
    """🔎 Librarian: find similar complaints + recalls."""
    res = search(state["complaint"], make=state.get("make"), k=5)
    complaints = [
        {"id": c["id"], "model": c["model"], "year": c["year"],
         "components": list(c["components"]), "summary": c["summary"],
         "similarity": round(float(c["similarity"]), 3)}
        for c in res["complaints"]
    ]
    recalls = [
        {"id": r["id"], "components": list(r["components"]), "summary": r["summary"],
         "consequence": r["consequence"], "remedy": r["remedy"],
         "similarity": round(float(r["similarity"]), 3)}
        for r in res["recalls"]
    ]
    return {"retrieved": {"complaints": complaints, "recalls": recalls},
            "critique": [], "retries": 0}


def analyze(state: State) -> dict:
    """🧑‍💼 Analyst: fill in the form using only the evidence."""
    messages = [("system", SYSTEM_PROMPT), ("user", build_user_prompt(state))]
    try:
        result = get_llm().invoke(messages)
        analysis = result if isinstance(result, dict) else result.model_dump()
    except Exception as err:  # LLM returned something unreadable → flag it, don't crash
        analysis = {"defect_category": "UNKNOWN OR OTHER", "matching_recalls": [],
                    "root_cause_hypothesis": f"Could not parse LLM output: {err}",
                    "confidence": "low", "evidence_ids": []}
    return {"analysis": analysis}


def critic(state: State) -> dict:
    """✅ Proofreader: plain rules, no AI. Catches invented IDs and invalid categories."""
    a = state["analysis"]
    complaint_ids = {c["id"] for c in state["retrieved"]["complaints"]}
    recall_ids = {r["id"] for r in state["retrieved"]["recalls"]}
    issues = []

    if a["defect_category"] not in allowed_categories():
        issues.append(f"'{a['defect_category']}' is not in ALLOWED CATEGORIES.")

    invented_recalls = [x for x in a["matching_recalls"] if x not in recall_ids]
    if invented_recalls:
        issues.append(f"These recalls are not in the evidence: {invented_recalls}")

    if not a["evidence_ids"]:
        issues.append("No evidence IDs cited.")
    invented_evidence = [x for x in a["evidence_ids"] if x not in complaint_ids | recall_ids]
    if invented_evidence:
        issues.append(f"These evidence IDs do not exist in the evidence: {invented_evidence}")

    retries = state.get("retries", 0) + (1 if issues else 0)
    return {"critique": issues, "retries": retries}


def human_review(state: State) -> dict:
    """👔 Boss: PAUSE here until a human resumes the graph with a decision."""
    decision = interrupt({
        "analysis": state["analysis"],
        "critique": state.get("critique", []),
        "retrieved": state["retrieved"],
    })
    return {"human_decision": decision}


# ── 4. Wire the steps together ────────────────────────────────────────────
def build_graph(human_in_loop: bool = True):
    """human_in_loop=False is used by the evaluation (Block 5): no pause, runs straight through."""
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("analyze", analyze)
    g.add_node("critic", critic)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "analyze")
    g.add_edge("analyze", "critic")

    next_if_ok = "human_review" if human_in_loop else END

    def route_after_critic(state: State) -> str:
        if state.get("critique") and state.get("retries", 0) <= MAX_RETRIES:
            return "analyze"        # send the form back
        return next_if_ok           # OK, or out of retries → pass on (problems stay flagged)

    if human_in_loop:
        g.add_node("human_review", human_review)
        g.add_edge("human_review", END)
        g.add_conditional_edges("critic", route_after_critic, ["analyze", "human_review"])
        return g.compile(checkpointer=InMemorySaver())  # checkpointer = what makes pausing possible

    g.add_conditional_edges("critic", route_after_critic, ["analyze", END])
    return g.compile()


# ── Demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one "case file" ID

    complaint = ("While braking at low speed the pedal went soft and the car took much "
                 "longer to stop than usual. A brake warning light came on in the dashboard.")
    print("COMPLAINT:", complaint, "\n")
    print("thinking ... (a small local LLM can take 10-40 seconds)\n")

    result = graph.invoke({"complaint": complaint, "make": "BMW"}, config)

    paused = result["__interrupt__"][0].value
    print("── AGENT ANALYSIS ──")
    print(json.dumps(paused["analysis"], indent=2))
    print("\ncritic:", paused["critique"] or "all checks passed ✅")
    print("times sent back by critic:", result.get("retries", 0))

    print("\n⏸  graph PAUSED — waiting for human review")
    final = graph.invoke(Command(resume={"action": "approve", "reviewer": "demo"}), config)
    print("▶  resumed. human decision:", final["human_decision"])