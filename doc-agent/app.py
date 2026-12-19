"""Fin Risk Copilot demo:  streamlit run app.py   (from the doc-agent folder)

Tab 1  Covenant agent    LangGraph: extract covenants (self-correcting) → test this quarter's
                         figures → breach? → RAG explanation → analyst approves / escalates / rejects
Tab 2  Compliance Q&A    RAG over the compliance knowledge base, answers cite [n] passages
"""
import json
import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.types import Command

from agent import llm
from agent import regulations as R
from agent.graph import MAX_ATTEMPTS, build_graph, check_financials, locate
from agent.memory import FailureMemory

DOCS = Path(__file__).parent / "data" / "docs"
DEMO_MAX_ACTIONS = int(os.getenv("DEMO_MAX_ACTIONS", "12"))   # LLM actions per visit (free tier)

st.set_page_config(page_title="Fin Risk Copilot", page_icon="🏦", layout="wide")


# ── shared resources (one per server) ─────────────────────────────────────
@st.cache_resource(show_spinner="Indexing the compliance knowledge base…")
def reg_index():
    return R.RegulationIndex(llm.embed_many, llm.EMBED_DIM)


@st.cache_resource
def failure_memory():
    return FailureMemory(llm.embed, llm.EMBED_DIM, path=":memory:")


@st.cache_resource
def graph():
    explain = lambda breaches: R.explain_breach(breaches, reg_index(), llm.generate_text)
    return build_graph(llm.generate_json, failure_memory(), explain_fn=explain)


@st.cache_data
def samples():
    gold = json.loads((DOCS / "gold.json").read_text())
    return {p.stem: gold.get(p.stem, {}).get("borrower", p.stem) for p in sorted(DOCS.glob("agreement_*.txt"))}


def spend() -> bool:
    n = st.session_state.get("actions", 0)
    if n >= DEMO_MAX_ACTIONS:
        st.warning("Demo limit reached for this visit (free API tier). Thanks for trying it!")
        return False
    st.session_state["actions"] = n + 1
    return True


NODE_LABEL = {"locate": "📄 Locate covenant sections", "extract": "🧠 Extract with Gemini (JSON)",
              "validate": "✅ Validate with Pydantic rules", "check_breach": "📊 Test actual figures",
              "explain": "📚 Explain breach (RAG)", "human_review": "🧑‍⚖️ Human review"}


def describe(node: str, upd: dict) -> str:
    if node == "locate":
        return f"kept {len(upd.get('text', '')):,} relevant characters of the agreement"
    if node == "extract":
        return f"attempt {upd.get('attempts')} of {MAX_ATTEMPTS}"
    if node == "validate":
        if upd.get("result"):
            return f"valid: {len(upd['result']['covenants'])} covenants"
        err = (upd.get("errors") or ["?"])[-1].splitlines()
        hint = " · retrying with the error" + (" + a similar past fix from Qdrant" if upd.get("few_shots") else "")
        return f"rejected: {' '.join(err[:2])[:160]}{hint}"
    if node == "check_breach":
        b = upd.get("breaches", [])
        return f"{len(b)} breach(es)" if b else "all covenants met"
    if node == "explain":
        return f"note with {len((upd.get('explanation') or {}).get('sources', []))} cited passages"
    return ""


def fmt_threshold(c: dict) -> str:
    v = c["threshold"]
    return f"${v:,.0f}" if c["unit"] == "usd" else f"{v:.2f}x"


# ── page ─────────────────────────────────────────────────────────────────
st.title("🏦 Fin Risk Copilot")
st.caption("Agentic covenant monitoring with human-in-the-loop review, plus a compliance RAG assistant. "
           "The credit agreements are synthetic samples; the knowledge base is educational, not legal advice.")
if not os.getenv("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set. Add it to .env (local) or the app's Secrets (Streamlit Cloud).")
    st.stop()
if "sid" not in st.session_state:
    st.session_state["sid"] = uuid.uuid4().hex[:8]

tab_agent, tab_qa, tab_how = st.tabs(["🤖 Covenant agent", "📚 Compliance assistant", "ℹ️ How it works"])

# ── tab 1: covenant agent ────────────────────────────────────────────────
with tab_agent:
    names = samples()
    left, right = st.columns([2, 1])
    choice = left.selectbox("Credit agreement", [*names, "Paste my own"],
                            format_func=lambda k: f"{names[k]} ({k})" if k in names else k)
    if choice == "Paste my own":
        text = st.text_area("Agreement text", height=200,
                            placeholder="Paste the financial covenants section of a credit agreement…")
    else:
        text = (DOCS / f"{choice}.txt").read_text(encoding="utf-8")
        with right.expander("Read the covenant sections"):
            st.text(locate(text)[:4000])

    if st.button("▶️ Run the agent", type="primary", disabled=not text.strip()):
        if spend():
            cfg = {"configurable": {"thread_id": f"{st.session_state['sid']}-{uuid.uuid4().hex[:6]}"}}
            steps = []
            with st.status("Agent working…", expanded=True) as box:
                try:
                    for chunk in graph().stream({"doc_id": choice, "raw_text": text, "financials": {}},
                                                cfg, stream_mode="updates"):
                        for node, upd in chunk.items():
                            steps.append((NODE_LABEL.get(node, node), describe(node, upd or {})))
                            box.write(f"**{steps[-1][0]}**: {steps[-1][1]}")
                    box.update(label="Extraction finished", state="complete")
                    st.session_state["run"] = {"cfg": cfg, "steps": steps, "doc": choice}
                except Exception as e:  # noqa: BLE001
                    box.update(label="Agent failed", state="error")
                    st.error(f"Could not run the agent: {e}")

    run = st.session_state.get("run")
    if run:
        state = graph().get_state(run["cfg"])
        v = state.values
        res = v.get("result")
        st.divider()
        if not res:
            st.error(f"No valid extraction after {v.get('attempts')} attempts. Validator errors:")
            st.code("\n\n".join(v.get("errors", []))[-2000:])
        else:
            fixed = len(v.get("errors", []))
            st.subheader(f"{res['borrower']}: {len(res['covenants'])} financial covenants")
            st.caption(f"{v.get('attempts')} LLM attempt(s)"
                       + (f", self-corrected {fixed} validation error(s)" if fixed else ", valid on the first try"))
            st.dataframe(pd.DataFrame([{"Covenant": c["type"].replace("_", " "), "Rule": c["comparator"],
                                        "Limit": fmt_threshold(c), "Tested": c["test_frequency"],
                                        "Quote from the agreement": c["source_quote"]}
                                       for c in res["covenants"]]),
                         use_container_width=True, hide_index=True)

            st.markdown("#### This quarter's actual figures")
            st.caption("Pre-filled with a stressed quarter (about 10% past each limit) so you can see the review "
                       "step. Change them and re-test; no new LLM call is needed.")
            fin, cols = {}, st.columns(min(4, len(res["covenants"])))
            for i, c in enumerate(res["covenants"]):
                if c["type"] == "other":
                    continue
                stress = c["threshold"] * (1.1 if c["comparator"] == "<=" else 0.9)
                fin[c["type"]] = cols[i % len(cols)].number_input(
                    f"{c['type'].replace('_', ' ')} ({c['comparator']} {fmt_threshold(c)})",
                    value=float(round(stress, 2)), key=f"fin_{run['cfg']['configurable']['thread_id']}_{i}",
                    format="%.2f" if c["unit"] == "ratio" else "%.0f")
            if st.button("📊 Test compliance"):
                if spend():
                    with st.spinner("Testing figures and preparing the review…"):
                        check_financials(graph(), run["cfg"], fin)
                    st.rerun()

            if v.get("financials"):
                if state.next == ("human_review",):
                    st.warning("⚠️ **Covenant breach: analyst approval required.** The agent has paused.")
                    st.dataframe(pd.DataFrame([{"Covenant": b["type"].replace("_", " "),
                                                "Limit": f"{b['comparator']} {fmt_threshold(b)}",
                                                "Actual": f"${b['actual']:,.0f}" if b["unit"] == "usd"
                                                else f"{b['actual']:.2f}x"} for b in v["breaches"]]),
                                 use_container_width=True, hide_index=True)
                    ex = v.get("explanation") or {}
                    if ex.get("note"):
                        st.info(ex["note"])
                        for i, s in enumerate(ex.get("sources", []), 1):
                            st.caption(f"[{i}] {s['title']}: {s['heading']} · {s['source']}")
                    with st.form("review"):
                        decision = st.radio("Decision", ["escalate", "approve", "reject"], horizontal=True,
                                            help="approve = accept the breach finding (e.g. start waiver talks); "
                                                 "escalate = send to credit committee; reject = finding is wrong")
                        note = st.text_input("Reason (goes to the audit trail)")
                        if st.form_submit_button("Submit decision", type="primary"):
                            graph().invoke(Command(resume={"decision": decision, "reviewer": "demo analyst",
                                                           "note": note}), run["cfg"])
                            st.rerun()
                elif v.get("review"):
                    r = v["review"]
                    st.success(f"Decision recorded: **{r['decision']}** by {r['reviewer']}"
                               + (f" · “{r['note']}”" if r.get("note") else ""))
                elif not v.get("breaches"):
                    st.success("✅ All covenants met for these figures.")

        with st.expander(f"🔧 Agent steps ({len(run['steps'])})"):
            for label, info in run["steps"]:
                st.markdown(f"**{label}**: {info}")

# ── tab 2: compliance Q&A ────────────────────────────────────────────────
with tab_qa:
    st.caption("Answers come only from the compliance knowledge base (covenants, breach remedies, Basel III, "
               "RBI SMA/NPA rules, AML reporting, model risk) and cite their passages.")
    examples = ["When does a term loan become an NPA in India?",
                "What can a borrower do after breaching a leverage covenant?",
                "What are the Basel III minimum capital ratios?",
                "How fast must a bank in India report a suspicious transaction?"]
    picked = st.radio("Try one", examples, index=None, horizontal=False)
    q = st.text_input("Or ask your own question", value=picked or "")
    if st.button("Ask", type="primary", disabled=not q.strip()) and spend():
        with st.spinner("Searching the knowledge base…"):
            try:
                st.session_state["qa"] = R.answer_question(q.strip(), reg_index(), llm.generate_text)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not answer right now: {e}")
    a = st.session_state.get("qa")
    if a:
        with st.container(border=True):
            st.markdown(a["answer"])
            for i, s in enumerate(a["sources"], 1):
                st.caption(f"[{i}] {s['title']}: {s['heading']} · {s['source']}")
        with st.expander("Retrieved passages (vector search scores)"):
            for h in a["retrieved"]:
                st.markdown(f"`{h['score']:.2f}` **{h['heading']}**: {h['text'][:220]}…")

# ── tab 3: how it works ──────────────────────────────────────────────────
with tab_how:
    st.markdown("""
**Covenant agent (LangGraph)**
```
locate ─► extract (Gemini, JSON) ─► validate (Pydantic rules) ─ok─► check figures ─breach─► explain (RAG) ─► human review (interrupt)
              ▲                          │ error
              └── error + similar past fix from Qdrant ◄┘   (max 3 attempts)
```
- **Self-correction:** validation errors are fed back into the next attempt; fixes that worked are stored in
  Qdrant and reused as few-shot examples when a similar error appears.
- **Human-in-the-loop:** a breach pauses the graph (`interrupt`). Nothing is escalated until an analyst decides,
  and the decision is stored in the graph state for the audit trail.
- **Re-testing figures** edits the graph state and resumes from the breach check, so the agreement is not re-read.

**Compliance assistant (RAG):** Gemini embeddings in a Qdrant collection, top-k retrieval with a relevance
threshold, answers restricted to the retrieved passages, invalid citations dropped, uncited answers refused.

Full platform (Kafka streaming, Drools rules, PyTorch fraud scorer, Spring Boot service) is in the repository README.
""")
