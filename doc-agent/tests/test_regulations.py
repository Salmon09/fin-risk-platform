"""Compliance RAG + breach explanation. Embeddings and the LLM are faked; no keys needed."""
import json
import math
import re

from langgraph.types import Command

from agent import regulations as R
from agent.graph import build_graph, check_financials, run
from tests.test_graph import DOC, GOOD, scripted

VOCAB = ["leverage", "interest", "coverage", "liquidity", "breach", "default", "waiver", "cure",
         "basel", "cet1", "npa", "sma", "overdue", "str", "suspicious", "sar", "model", "capex",
         "fixed", "net", "worth", "certificate", "rbi", "crar"]


def fake_embed_many(texts, task=""):
    """Bag-of-keywords vectors: enough for retrieval to be meaningful in tests."""
    out = []
    for t in texts:
        words = re.findall(r"[a-z0-9]+", t.lower())
        v = [float(sum(w.startswith(k) for w in words)) for k in VOCAB] + [0.01]
        n = math.sqrt(sum(x * x for x in v))
        out.append([x / n for x in v])
    return out


def index():
    return R.RegulationIndex(fake_embed_many, len(VOCAB) + 1)


def test_corpus_loads_with_sources():
    ps = R.load_passages()
    assert len(ps) >= 18 and all(p.source and p.text for p in ps)
    assert len({p.pid for p in ps}) == len(ps)


def test_retrieval_finds_the_right_passage():
    top = index().search("when does an overdue loan become NPA in India", k=2)
    assert any("non-performing" in h["heading"].lower() for h in top)
    top = index().search("what are the options after a covenant breach: waiver or equity cure", k=3)
    assert {"Waivers and amendments", "Equity cure rights"} & {h["heading"] for h in top}


def test_answer_is_cited_and_renumbered():
    gen = lambda prompt, system=None: "An NPA is overdue for more than 90 days [R2]. Also [R9]."
    out = R.answer_question("When is a term loan NPA under RBI rules, overdue days?", index(), gen)
    assert not out["refused"] and out["answer"].endswith("[1]. Also.")
    assert len(out["sources"]) == 1


def test_unrelated_question_is_refused_without_llm_call():
    calls = []
    out = R.answer_question("best pizza in Pune", index(), lambda p, system=None: calls.append(p))
    assert out["refused"] and not calls


def test_answer_without_valid_citation_is_refused():
    out = R.answer_question("leverage ratio breach default", index(), lambda p, system=None: "Trust me.")
    assert out["refused"]


def test_breach_explanation_flows_into_human_review():
    idx = index()
    seen = {}

    def gen_text(prompt, system=None):
        seen["prompt"] = prompt
        return "A leverage breach is an Event of Default [R1]; lenders often grant a waiver [R2]."
    explain = lambda breaches: R.explain_breach(breaches, idx, gen_text)
    g = build_graph(scripted(json.dumps(GOOD)), explain_fn=explain)
    out = run(g, "e1", DOC, financials={"max_leverage_ratio": 4.2})
    st = out["state"]
    assert st.next == ("human_review",)
    payload = st.tasks[0].interrupts[0].value
    assert "[1]" in payload["explanation"]["note"] and payload["explanation"]["sources"]
    assert "actual 4.2" in seen["prompt"]
    g.invoke(Command(resume={"decision": "approve", "reviewer": "t", "note": ""}), out["config"])
    assert g.get_state(out["config"]).values["review"]["decision"] == "approve"


def test_explain_failure_does_not_block_review():
    def boom(breaches):
        raise RuntimeError("quota")
    g = build_graph(scripted(json.dumps(GOOD)), explain_fn=boom)
    st = run(g, "e2", DOC, financials={"max_leverage_ratio": 4.2})["state"]
    assert st.next == ("human_review",) and "unavailable" in st.values["explanation"]["note"]


def test_retest_new_financials_without_new_llm_call():
    gen = scripted(json.dumps(GOOD))             # only ONE scripted LLM output available
    g = build_graph(gen)
    out = run(g, "e3", DOC)                       # extract only, no financials
    assert out["state"].next == () and out["state"].values["breaches"] == []
    st = check_financials(g, out["config"], {"max_leverage_ratio": 4.5})["state"]
    assert st.next == ("human_review",) and st.values["breaches"][0]["actual"] == 4.5
    assert len(gen.calls) == 1
