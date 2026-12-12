"""Offline tests with a scripted fake LLM: no API keys needed."""
import json

from langgraph.types import Command

from agent.graph import build_graph, locate, run
from agent.memory import FailureMemory

GOOD = {"borrower": "Acme Corp", "covenants": [{
    "type": "max_leverage_ratio", "comparator": "<=", "threshold": 3.5, "unit": "ratio",
    "test_frequency": "quarterly",
    "source_quote": "The Borrower shall not permit the Leverage Ratio to exceed 3.50 to 1.00."}]}
BAD = json.loads(json.dumps(GOOD))
BAD["covenants"][0]["comparator"] = ">="   # violates business rule

DOC = "Lots of boilerplate... Section 7.1 Financial Covenants. The Borrower shall not permit the " \
      "Leverage Ratio to exceed 3.50 to 1.00 as of the last day of any fiscal quarter."


def fake_embed(text):  # deterministic 8-d vector
    v = [0.0] * 8
    for i, ch in enumerate(text[:200]):
        v[i % 8] += ord(ch) / 1000
    return v


def scripted(*outputs):
    it = iter(outputs)
    calls = []

    def gen(prompt):
        calls.append(prompt)
        return next(it)
    gen.calls = calls
    return gen


def test_self_correction_then_success():
    gen = scripted(json.dumps(BAD), json.dumps(GOOD))
    g = build_graph(gen, FailureMemory(fake_embed, 8, path=":memory:"))
    v = run(g, "d1", DOC)["state"].values
    assert v["attempts"] == 2 and v["result"]["borrower"] == "Acme Corp"
    assert not v["first_pass_valid"]
    assert "must use '<='" in gen.calls[1]          # error re-injected into the retry prompt


def test_gives_up_after_max_attempts():
    gen = scripted("not json", json.dumps(BAD), "{}")
    v = run(build_graph(gen), "d2", DOC)["state"].values
    assert v["attempts"] == 3 and v["result"] is None


def test_memory_few_shot_reused():
    mem = FailureMemory(fake_embed, 8, path=":memory:")
    run(build_graph(scripted(json.dumps(BAD), json.dumps(GOOD)), mem), "a", DOC)
    gen = scripted(json.dumps(BAD), json.dumps(GOOD))
    run(build_graph(gen, mem), "b", DOC)
    assert "was fixed like this" in gen.calls[1]


def test_breach_triggers_human_review():
    g = build_graph(scripted(json.dumps(GOOD)))
    out = run(g, "d3", DOC, financials={"max_leverage_ratio": 4.2})
    assert out["state"].next == ("human_review",)
    g.invoke(Command(resume={"decision": "escalate", "reviewer": "t", "note": ""}), out["config"])
    assert g.get_state(out["config"]).values["review"]["decision"] == "escalate"


def test_no_breach_ends():
    out = run(build_graph(scripted(json.dumps(GOOD))), "d4", DOC, financials={"max_leverage_ratio": 2.0})
    assert out["state"].next == () and out["state"].values["breaches"] == []


def test_locate_keeps_covenant_section():
    text = "x" * 50000 + " Financial Covenants: leverage ratio 3.5 " + "y" * 50000
    assert "Financial Covenants" in locate(text) and len(locate(text)) < 10000
