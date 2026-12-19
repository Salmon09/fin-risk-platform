"""Self-correcting covenant-extraction agent (LangGraph).

  locate ──► extract ──► validate ──ok──► check_breach ──breach──► explain (RAG) ──► human_review (interrupt) ──► END
                ▲            │                  └── no breach ───────────────────────────────────────────────► END
                └── retry ◄──┘ (error + similar past fixes re-injected into the prompt, max 3 attempts)

explain is optional: with an explain_fn, the reviewer gets a note grounded in the compliance
knowledge base (consequences, waiver / cure options) with [R#] citations before deciding.
"""
import json
import re
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from .schema import Comparator, CovenantExtraction

MAX_ATTEMPTS = 3
KEYWORDS = r"(financial covenant|leverage ratio|interest coverage|fixed charge coverage|" \
           r"minimum liquidity|net worth|capital expenditure)"

PROMPT = """You extract financial maintenance covenants from a credit agreement.
Return ONLY JSON of the form:
{{"borrower": str,
  "covenants": [{{"type": one of {types},
                 "comparator": "<=" or ">=",
                 "threshold": number (3.50:1.00 -> 3.5; $25,000,000 -> 25000000),
                 "unit": "ratio" or "usd",
                 "test_frequency": "quarterly" | "annual" | "monthly" | "ongoing",
                 "source_quote": exact sentence from the text}}]}}
{feedback}
AGREEMENT EXCERPTS:
{text}"""


class State(TypedDict, total=False):
    doc_id: str
    raw_text: str
    text: str
    financials: dict            # optional actuals, e.g. {"max_leverage_ratio": 4.1}
    attempts: int
    last_output: str
    errors: list[str]
    few_shots: list[dict]
    result: dict | None
    breaches: list[dict]
    review: dict | None
    explanation: dict | None
    first_pass_valid: bool
    prev_bad: str


def locate(text: str, window: int = 1500, max_chars: int = 24000, head_chars: int = 1500) -> str:
    """Keep only windows around covenant keywords: cuts tokens on 100+ page agreements."""
    spans = [(max(0, m.start() - window), m.end() + window)
             for m in re.finditer(KEYWORDS, text, flags=re.I)]
    head = text[:head_chars]  # parties / borrower name live on the first page
    if not spans:
        return text[:max_chars]
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    if merged[0][0] < head_chars:  # first window already covers the head
        merged[0] = (0, merged[0][1])
        return "\n...\n".join(text[s:e] for s, e in merged)[:max_chars]
    return (head + "\n...\n" + "\n...\n".join(text[s:e] for s, e in merged))[:max_chars]


def _strip_fences(s: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip())


def build_graph(generate_json, memory=None, use_memory: bool = True, explain_fn=None):
    from .schema import CovenantType

    def n_locate(state: State) -> State:
        return {"text": locate(state["raw_text"]), "attempts": 0, "errors": [], "few_shots": []}

    def n_extract(state: State) -> State:
        feedback = ""
        if state.get("errors"):
            feedback = ("\nYOUR PREVIOUS OUTPUT WAS REJECTED BY THE VALIDATOR.\n"
                        f"Previous output:\n{state['last_output'][:2000]}\n"
                        f"Validation errors:\n{state['errors'][-1]}\nFix exactly these errors.\n")
            for ex in state.get("few_shots", []):
                feedback += f"\nA similar past error:\n{ex['error']}\nwas fixed like this:\n{ex['fixed']}\n"
        out = generate_json(PROMPT.format(types=[t.value for t in CovenantType],
                                          feedback=feedback, text=state["text"]))
        return {"last_output": out, "attempts": state.get("attempts", 0) + 1}

    def n_validate(state: State) -> State:
        try:
            parsed = CovenantExtraction.model_validate(json.loads(_strip_fences(state["last_output"])))
        except (json.JSONDecodeError, ValidationError) as e:
            err = str(e)
            shots = memory.similar(err) if (memory and use_memory) else []
            return {"result": None, "errors": state["errors"] + [err], "few_shots": shots,
                    "prev_bad": state["last_output"],
                    "first_pass_valid": state.get("first_pass_valid", False)}
        # success after failure(s): remember the fix for next time
        if memory and state["errors"]:
            memory.add(state["errors"][-1], state.get("prev_bad", ""), state["last_output"])
        return {"result": parsed.model_dump(mode="json"),
                "first_pass_valid": state["attempts"] == 1}

    def route_after_validate(state: State) -> str:
        if state.get("result"):
            return "check_breach"
        return "extract" if state["attempts"] < MAX_ATTEMPTS else END

    def n_check_breach(state: State) -> State:
        actual = state.get("financials") or {}
        breaches = []
        for c in state["result"]["covenants"]:
            v = actual.get(c["type"])
            if v is None:
                continue
            ok = v <= c["threshold"] if c["comparator"] == Comparator.LTE.value else v >= c["threshold"]
            if not ok:
                breaches.append({**c, "actual": v})
        return {"breaches": breaches}

    def n_explain(state: State) -> State:
        try:
            return {"explanation": explain_fn(state["breaches"])}
        except Exception as e:  # noqa: BLE001  the reviewer still decides without the note
            return {"explanation": {"note": f"Explanation unavailable ({str(e)[:120]}).", "sources": []}}

    def n_human_review(state: State) -> State:
        # Pauses the graph; resumed with Command(resume={"decision": "...", "reviewer": "...", "note": "..."})
        decision = interrupt({"doc_id": state["doc_id"], "breaches": state["breaches"],
                              "explanation": state.get("explanation")})
        return {"review": decision}

    g = StateGraph(State)
    g.add_node("locate", n_locate)
    g.add_node("extract", n_extract)
    g.add_node("validate", n_validate)
    g.add_node("check_breach", n_check_breach)
    g.add_node("human_review", n_human_review)
    after_breach = "human_review"
    if explain_fn:
        g.add_node("explain", n_explain)
        g.add_edge("explain", "human_review")
        after_breach = "explain"
    g.set_entry_point("locate")
    g.add_edge("locate", "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", route_after_validate,
                            {"extract": "extract", "check_breach": "check_breach", END: END})
    g.add_conditional_edges("check_breach", lambda s: after_breach if s["breaches"] else END,
                            {after_breach: after_breach, END: END})
    g.add_edge("human_review", END)
    return g.compile(checkpointer=MemorySaver())


def check_financials(graph, config: dict, financials: dict) -> dict[str, Any]:
    """Re-test an already extracted agreement against new actual figures without calling the LLM
    again: the state is edited as if 'validate' had just finished, then the graph resumes from
    check_breach (and pauses at human_review if anything is breached)."""
    graph.update_state(config, {"financials": financials, "review": None, "explanation": None},
                       as_node="validate")
    graph.invoke(None, config)
    return {"config": config, "state": graph.get_state(config)}


def run(graph, doc_id: str, text: str, financials: dict | None = None) -> dict[str, Any]:
    cfg = {"configurable": {"thread_id": doc_id}}
    graph.invoke({"doc_id": doc_id, "raw_text": text, "financials": financials or {}}, cfg)
    return {"config": cfg, "state": graph.get_state(cfg)}
