"""Gemini wrapper (google-genai). Swappable: tests inject a fake."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))


@lru_cache(maxsize=1)
def _client():
    from google import genai
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set")
    return genai.Client(api_key=key)


def generate_json(prompt: str) -> str:
    from google.genai import types
    r = _client().models.generate_content(
        model=MODEL, contents=prompt,
        # JSON mode only: we deliberately do NOT pass a response_schema, so that the
        # Pydantic layer (with business rules) is the real validator.
        config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"))
    return r.text or ""


def embed(text: str) -> list[float]:
    from google.genai import types
    r = _client().models.embed_content(
        model=EMBED_MODEL, contents=[text],
        config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM))
    return r.embeddings[0].values


def generate_text(prompt: str, system: str | None = None) -> str:
    from google.genai import types
    r = _client().models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, system_instruction=system))
    return (r.text or "").strip()


def embed_many(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    from google.genai import types
    out = []
    for i in range(0, len(texts), 64):
        r = _client().models.embed_content(
            model=EMBED_MODEL, contents=texts[i:i + 64],
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIM))
        out.extend(e.values for e in r.embeddings)
    return out
