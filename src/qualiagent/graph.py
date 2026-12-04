"""
Block 3 – The agent (LangGraph).

  retrieve → analyze → critic ──(problems + retries left)──→ analyze
                          └────(ok, or out of retries)────→ human_review (PAUSE) → END

Run the demo:
    uv run python -m qualiagent.graph
"""

import json
import os
import re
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

# Words too generic to prove two categories are about the same part
GENERIC_WORDS = {"AND", "OR", "SYSTEM", "OTHER", "UNKNOWN", "EQUIPMENT"}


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
        description="IDs of the complaints/recalls you relied on, e.g. '11639786' or '20V064000'."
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


def clean_id(raw: str) -> str:
    """'ID 11639786' / 'RECALL 20V734000' / '[20V734000]' → '11639786' / '20V734000'.
    Small LLMs often copy labels along with IDs — fixing that is a job for code, not the LLM."""
    text = str(raw).strip().strip("[]()'\" ")
    text = re.sub(r"^(ID|RECALL|COMPLAINT)\s*[:#-]?\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def clean_ids(raw_ids: list) -> list[str]:
    seen, out = set(), []
    for x in raw_ids or []:
        c = clean_id(x)
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def same_part(category: str, components: list[str]) -> bool:
    """Does the recall's component overlap with the predicted category?
    e.g. 'ENGINE' vs 'ENGINE AND ENGINE COOLING' → True; 'ENGINE' vs 'AIR BAGS' → False."""
    cat_words = set(re.findall(r"[A-Z]+", category.upper())) - GENERIC_WORDS
    for comp in components:
        if comp == category or cat_words & (set(re.findall(r"[A-Z]+", comp.upper())) - GENERIC_WORDS):
            return True
    return False


SYSTEM_PROMPT = """You are an assistant for vehicle quality engineers.
Triage a NEW customer complaint using ONLY the evidence provided.

Rules:
- defect_category: pick exactly ONE from ALLOWED CATEGORIES, copied exactly.
- matching_recalls: only recall IDs from RECALLS that describe the SAME defect as the complaint
  AND the same part as your defect_category. [] if none fits.
- evidence_ids: the IDs you actually relied on (the value before the first '|').
- Never invent IDs. If the evidence is weak, say so and use confidence "low"."""


def format_evidence(retrieved: dict) -> str:
    lines = ["SIMILAR PAST COMPLAINTS (id | vehicle | parts | text):"]
    for c in retrieved["complaints"]:
        lines.append(
            f"- {c['id']} | {c['model']} {c['year']} | {', '.join(c['components'])} "
            f"| {c['summary'][:400]}"
        )
    lines.append("\nRECALLS (id | parts | text):")
    for r in retrieved["recalls"]:
        lines.append(
            f"- {r['id']} | {', '.join(r['components'])} "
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

    # Deterministic clean-up: strip labels like 'ID ' / 'RECALL ' the LLM may copy
    analysis["matching_recalls"] = clean_ids(analysis.get("matching_recalls"))
    analysis["evidence_ids"] = clean_ids(analysis.get("evidence_ids"))
    analysis["defect_category"] = str(analysis.get("defect_category", "")).strip().upper()
    return {"analysis": analysis}


def critic(state: State) -> dict:
    """✅ Proofreader: plain rules, no AI."""
    a = state["analysis"]
    complaint_ids = {c["id"] for c in state["retrieved"]["complaints"]}
    recalls_by_id = {r["id"]: r for r in state["retrieved"]["recalls"]}
    issues = []

    # Rule 1: category must be a real one
    if a["defect_category"] not in allowed_categories():
        issues.append(f"'{a['defect_category']}' is not in ALLOWED CATEGORIES.")

    # Rule 2: recalls must exist in the evidence …
    invented = [x for x in a["matching_recalls"] if x not in recalls_by_id]
    if invented:
        issues.append(f"These recalls are not in the evidence: {invented}")

    # Rule 3: … AND be about the same part as the predicted category
    for rid in a["matching_recalls"]:
        if rid in recalls_by_id and not same_part(a["defect_category"], recalls_by_id[rid]["components"]):
            issues.append(
                f"Recall {rid} is about {recalls_by_id[rid]['components']}, "
                f"not {a['defect_category']}. Remove it or pick the correct recall."
            )

    # Rule 4: evidence must be cited and must exist
    if not a["evidence_ids"]:
        issues.append("No evidence IDs cited.")
    fake_evidence = [x for x in a["evidence_ids"] if x not in complaint_ids | set(recalls_by_id)]
    if fake_evidence:
        issues.append(f"These evidence IDs do not exist in the evidence: {fake_evidence}")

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
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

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