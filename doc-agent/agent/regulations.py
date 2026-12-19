"""Compliance RAG: retrieval over the regulation / credit-policy knowledge base, plus grounded,
cited answers.

  data/regulations/*.md ──split by "## "──► passages ──embed──► Qdrant collection "regulations"
  question / breach ──embed──► top-k passages [R1..Rk] ──► LLM answer citing [R#] only
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "regulations"
COLLECTION = "regulations"
MIN_SCORE = 0.45        # below this the passage is considered unrelated

NOT_COVERED = "The compliance knowledge base does not cover this question."
QA_SYSTEM = f"""You are a credit-risk and compliance assistant for bank analysts.
Answer in 2 to 5 sentences using ONLY the numbered passages given. After each fact cite its
passage tag, e.g. [R2]. Never cite a tag you were not given. Do not give legal advice.
If the passages do not answer the question, reply exactly: "{NOT_COVERED}\""""

BREACH_SYSTEM = """You write a short note for a credit analyst who must approve, escalate or
reject a detected covenant breach. Using ONLY the numbered passages, explain in 3 to 5
sentences what the breach means for the lender, the usual consequences and the realistic
options (for example waiver, amendment or equity cure). Cite passage tags like [R1] after each
fact. Do not decide for the analyst."""


@dataclass
class Passage:
    pid: str            # e.g. "02_breach_and_remedies#3"
    title: str          # document title
    heading: str        # "## " heading
    source: str         # "Source:" line of the document
    text: str


def load_passages(corpus_dir: Path = CORPUS_DIR) -> list[Passage]:
    out = []
    for f in sorted(corpus_dir.glob("*.md")):
        if f.name.lower() == "readme.md":
            continue
        raw = f.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", raw, re.M).group(1).strip()
        m = re.search(r"^Sources?: (.+)$", raw, re.M)
        source = m.group(1).strip() if m else ""
        for i, block in enumerate(re.split(r"^## ", raw, flags=re.M)[1:], 1):
            heading, _, body = block.partition("\n")
            out.append(Passage(f"{f.stem}#{i}", title, heading.strip(), source, " ".join(body.split())))
    return out


class RegulationIndex:
    """Vector index of the knowledge base in Qdrant (in-memory by default, or QDRANT_URL)."""

    def __init__(self, embed_many_fn, dim: int, passages: list[Passage] | None = None,
                 client: QdrantClient | None = None):
        self.embed_many = embed_many_fn
        self.passages = passages if passages is not None else load_passages()
        self.client = client or QdrantClient(":memory:")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(COLLECTION, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        vecs = self.embed_many([f"{p.heading}. {p.text}" for p in self.passages], "RETRIEVAL_DOCUMENT")
        self.client.upsert(COLLECTION, points=[
            PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, p.pid)), vector=v, payload=p.__dict__)
            for p, v in zip(self.passages, vecs)])

    def search(self, query: str, k: int = 4) -> list[dict]:
        qv = self.embed_many([query], "RETRIEVAL_QUERY")[0]
        res = self.client.query_points(COLLECTION, query=qv, limit=k).points
        return [{**p.payload, "score": round(float(p.score), 3)} for p in res]


def _context(hits: list[dict]) -> str:
    return "\n\n".join(f"[R{i}] {h['title']}: {h['heading']}\n{h['text']}" for i, h in enumerate(hits, 1))


def link_citations(answer: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """Keep only valid [R#] tags; renumber them 1..n in order of use; return the cited passages."""
    order: list[int] = []
    for group in re.findall(r"\[(R\d+(?:\s*,\s*R\d+)*)\]", answer):
        for n in map(int, re.findall(r"R(\d+)", group)):
            if 1 <= n <= len(hits) and n not in order:
                order.append(n)
    new = {n: i for i, n in enumerate(order, 1)}

    def repl(m):
        refs = [new[n] for n in map(int, re.findall(r"R(\d+)", m.group(1))) if n in new]
        return f" [{', '.join(str(r) for r in refs)}]" if refs else ""
    text = re.sub(r"\s*\[(R\d+(?:\s*,\s*R\d+)*)\]", repl, answer).strip()
    return text, [hits[n - 1] for n in order]


def answer_question(question: str, index: RegulationIndex, generate_text, k: int = 4) -> dict:
    hits = index.search(question, k)
    best = max((h["score"] for h in hits), default=0.0)
    out = {"question": question, "answer": NOT_COVERED, "sources": [], "refused": True,
           "best_score": best, "retrieved": hits}
    if best < MIN_SCORE:
        return out
    raw = generate_text(f"Passages:\n\n{_context(hits)}\n\nQuestion: {question}", system=QA_SYSTEM)
    if NOT_COVERED in raw:
        return out
    text, sources = link_citations(raw, hits)
    if sources:                     # an answer without a valid citation is not trusted
        out.update(answer=text, sources=sources, refused=False)
    return out


def explain_breach(breaches: list[dict], index: RegulationIndex, generate_text, k: int = 4) -> dict:
    """Grounded note for the human reviewer: what the breach means and the usual options."""
    kinds = ", ".join(sorted({b["type"].replace("_", " ") for b in breaches}))
    hits = index.search(f"breach of {kinds} covenant event of default consequences waiver equity cure", k)
    facts = "\n".join(f"- {b['type']}: limit {b['comparator']} {b['threshold']:g} {b['unit']}, "
                      f"actual {b['actual']:g}" for b in breaches)
    raw = generate_text(f"Passages:\n\n{_context(hits)}\n\nDetected breaches:\n{facts}", system=BREACH_SYSTEM)
    text, sources = link_citations(raw, hits)
    return {"note": text, "sources": sources}
