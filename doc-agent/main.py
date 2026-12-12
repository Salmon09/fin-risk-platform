"""Extract covenants from one agreement, with human review when a breach is detected.

python main.py data/docs/agreement_01.txt --financials min_interest_coverage=1.5
(several: --financials max_leverage_ratio=4.2 min_liquidity=15000000)
"""
import argparse
import json
from pathlib import Path

from langgraph.types import Command

from agent import llm
from agent.graph import build_graph, run
from agent.memory import FailureMemory


def read_doc(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if path.suffix.lower() in (".htm", ".html"):
        import re
        return re.sub(r"<[^>]+>", " ", path.read_text(errors="ignore"))
    return path.read_text(errors="ignore")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("--financials", nargs="*", default=[],
                    help="actual values as type=value, e.g. max_leverage_ratio=4.2")
    a = ap.parse_args()

    mem = FailureMemory(llm.embed, llm.EMBED_DIM)
    graph = build_graph(llm.generate_json, mem)
    p = Path(a.doc)
    fin = {k: float(v) for k, v in (x.split("=", 1) for x in a.financials)}
    out = run(graph, p.stem, read_doc(p), fin)
    st = out["state"]

    print(f"attempts: {st.values.get('attempts')}")
    if st.values.get("errors"):
        print("validator errors fixed along the way:", len(st.values["errors"]))
    print(json.dumps(st.values.get("result"), indent=2))

    if st.next:  # paused at human_review
        print("\n⚠️  COVENANT BREACH — human review required")
        print(json.dumps(st.tasks[0].interrupts[0].value, indent=2))
        decision = input("approve / escalate / reject? ").strip() or "escalate"
        note = input("note: ")
        graph.invoke(Command(resume={"decision": decision, "reviewer": "analyst", "note": note}),
                     out["config"])
        print("review recorded:", graph.get_state(out["config"]).values["review"])

    mem.client.close()  # close the local Qdrant store cleanly before Python exits
