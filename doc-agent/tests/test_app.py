"""Headless Streamlit test of the demo flow with a fake Gemini (no keys, no network)."""
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from agent import llm
from tests.test_regulations import VOCAB, fake_embed_many

APP = str(Path(__file__).resolve().parents[1] / "app.py")
GOLD = json.loads((Path(APP).parent / "data/docs/gold.json").read_text())["agreement_01"]
EXTRACTION = {"borrower": GOLD["borrower"], "covenants": [
    {**c, "test_frequency": "quarterly", "source_quote": f"The Borrower shall comply with the {c['type']} test."}
    for c in GOLD["covenants"]]}


@pytest.fixture
def fake_llm(monkeypatch):
    calls = {"json": 0, "text": 0}

    def gen_json(prompt):
        calls["json"] += 1
        return json.dumps(EXTRACTION)

    def gen_text(prompt, system=None):
        calls["text"] += 1
        return "Breaching a financial covenant is an Event of Default [R1]; a waiver is the usual fix [R2]."
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(llm, "generate_json", gen_json)
    monkeypatch.setattr(llm, "generate_text", gen_text)
    monkeypatch.setattr(llm, "embed_many", fake_embed_many)
    monkeypatch.setattr(llm, "embed", lambda t: fake_embed_many([t])[0])
    monkeypatch.setattr(llm, "EMBED_DIM", len(VOCAB) + 1)
    st.cache_resource.clear()
    return calls


def test_full_review_flow(fake_llm):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()                                   # ▶️ Run the agent
    assert any("Northwind" in s.value for s in at.subheader)
    test_btn = next(b for b in at.button if "Test compliance" in b.label)
    test_btn.click().run()                                       # stressed figures -> breach
    assert any("analyst approval required" in w.value for w in at.warning)
    assert any("Event of Default [1]" in i.value for i in at.info)   # RAG note, renumbered citation
    at.radio[0].set_value("approve")
    at.text_input[0].input("start waiver talks")
    next(b for b in at.button if "Submit decision" in b.label).click().run()
    assert any("Decision recorded: **approve**" in s.value for s in at.success)
    assert fake_llm["json"] == 1                                 # re-test did not call the LLM again


def test_figures_within_limits_pass(fake_llm):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button[0].click().run()
    for ni in at.number_input:                                   # move every figure to the safe side
        cov = next(c for c in EXTRACTION["covenants"] if c["type"].replace("_", " ") in ni.label)
        ni.set_value(cov["threshold"] * (0.9 if cov["comparator"] == "<=" else 1.1))
    next(b for b in at.button if "Test compliance" in b.label).click().run()
    assert any("All covenants met" in s.value for s in at.success)


def test_compliance_qa_tab(fake_llm):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("What can a borrower do after breaching a leverage covenant waiver?").run()
    next(b for b in at.button if b.label == "Ask").click().run()
    assert any("Event of Default [1]" in m.value for m in at.markdown)
