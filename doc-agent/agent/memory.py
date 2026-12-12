"""Qdrant 'error-trajectory memory': stores past validation failures + the fix that worked,
retrieved as few-shot examples when a similar error happens again."""
import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "extraction_failures"


class FailureMemory:
    def __init__(self, embed_fn, dim: int, url: str | None = None, path: str | None = None):
        self.embed = embed_fn
        url = url or os.getenv("QDRANT_URL")
        if url:
            self.client = QdrantClient(url=url)
        elif path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=path or os.getenv("QDRANT_PATH", "data/qdrant"))
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(COLLECTION, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    def add(self, error: str, bad_output: str, fixed_output: str) -> None:
        self.client.upsert(COLLECTION, points=[PointStruct(
            id=str(uuid.uuid4()), vector=self.embed(error),
            payload={"error": error, "bad": bad_output[:1500], "fixed": fixed_output[:1500]})])

    def similar(self, error: str, k: int = 2) -> list[dict]:
        res = self.client.query_points(COLLECTION, query=self.embed(error), limit=k).points
        return [p.payload for p in res if p.score > 0.5]
