"""Evaluate the covenant-extraction agent, WITHOUT vs WITH Qdrant failure memory.

python -m eval.run_eval --docs data/docs

Reports per run:
  - first-pass schema validity  (valid on the 1st LLM call)
  - final schema validity       (valid after self-correction, max 3 attempts)
  - mean attempts per document  (LLM calls)
  - extraction precision / recall vs data/docs/gold.json (type + comparator + threshold within 1%)
The memory run is done second, after memory has been filled by the first pass.
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

from agent import llm
from agent.graph import build_graph, run
from agent.memory import FailureMemory
from main import read_doc

PAUSE = 4  # seconds between documents (Gemini free-tier rate limits)


def with_retry(fn, *args, **kw):
    for wait in (20, 40, 60, None):
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001
            if wait is None or not any(k in str(e) for k in ("429", "RESOURCE_EXHAUSTED", "quota", "503")):
                raise
            print(f"   rate-limited, waiting {wait}s...", flush=True)
            time.sleep(wait)


def same(pred, gold):
    return (pred["type"] == gold["type"] and pred["comparator"] == gold["comparator"]
            and abs(pred["threshold"] - gold["threshold"]) <= 0.01 * gold["threshold"])


def evaluate(label, graph, docs, gold):
    first, final, attempts, tp, n_pred, n_gold = [], [], [], 0, 0, 0
    for i, d in enumerate(docs, 1):
        v = with_retry(run, graph, f"{label}-{d.stem}", read_doc(d))["state"].values
        ok = v.get("result") is not None
        first.append(bool(v.get("first_pass_valid")))
        final.append(ok)
        attempts.append(v.get("attempts", 0))
        if d.stem in gold:
            g = gold[d.stem]["covenants"]
            p = v["result"]["covenants"] if ok else []
            n_gold += len(g)
            n_pred += len(p)
            tp += sum(any(same(x, y) for x in p) for y in g)
        print(f"[{label} {i}/{len(docs)}] {d.name}: attempts={v.get('attempts')} valid={ok}", flush=True)
        time.sleep(PAUSE)
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1)
    return {"docs": len(docs), "first_pass_valid_%": pct(first), "final_valid_%": pct(final),
            "mean_attempts": round(st.mean(attempts), 2),
            "precision_%": round(100 * tp / n_pred, 1) if n_pred else None,
            "recall_%": round(100 * tp / n_gold, 1) if n_gold else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/docs")
    folder = Path(ap.parse_args().docs)
    docs = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".txt", ".pdf", ".htm", ".html"))
    gold_path = folder / "gold.json"
    gold = json.loads(gold_path.read_text()) if gold_path.exists() else {}

    mem = FailureMemory(llm.embed, llm.EMBED_DIM, path="data/qdrant_eval")
    no_mem = evaluate("no-memory", build_graph(llm.generate_json, mem, use_memory=False), docs, gold)
    with_mem = evaluate("memory", build_graph(llm.generate_json, mem, use_memory=True), docs, gold)

    a0, a1 = no_mem["mean_attempts"], with_mem["mean_attempts"]
    report = {"without_memory": no_mem, "with_memory": with_mem,
              "retry_overhead_reduction_%": round(100 * (a0 - a1) / (a0 - 1), 1) if a0 > 1 else 0.0}
    print(json.dumps(report, indent=2))
    Path("eval/results.json").write_text(json.dumps(report, indent=2))
    mem.client.close()
