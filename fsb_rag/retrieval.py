"""Index + search. Dense search is wired; hybrid and rerank are YOURS to write.

Memory design (Render free: 512 MB): chunk vectors are computed once at build
time (`python scripts/build_index.py`) and stored in data/index/. At runtime
only the query is embedded (FastEmbed, on the server, no OpenRouter request),
so an answer costs exactly one model call and the server never embeds the
whole report. If the stored index is missing or stale (chunking changed), it
is rebuilt on the fly, in small batches to cap the memory spike.
"""
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models

from .chunking import Chunk, chunk
from .config import ROOT, settings
from .ingest import load_pages

COLLECTION = "fsb"
INDEX_DIR = ROOT / "data" / "index"
EMBED_BATCH = 8  # small batches keep onnxruntime's memory spike low


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embedding_model)


def embed_queries(texts: list[str]) -> np.ndarray:
    return np.array(list(_embedder().query_embed(texts)), dtype=np.float32)


def _fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256(settings.embedding_model.encode())
    for c in chunks:
        h.update(f"{c.id}|{c.page}|{c.section}|{c.text}".encode())
    return h.hexdigest()


def build_artifacts(chunks: list[Chunk]) -> np.ndarray:
    vecs = np.array(
        list(_embedder().embed([c.text for c in chunks], batch_size=EMBED_BATCH)), dtype=np.float32
    )
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vecs)
    (INDEX_DIR / "meta.json").write_text(
        json.dumps({"fingerprint": _fingerprint(chunks), "model": settings.embedding_model})
    )
    return vecs


def load_vectors(chunks: list[Chunk]) -> np.ndarray:
    meta_p, vec_p = INDEX_DIR / "meta.json", INDEX_DIR / "vectors.npy"
    if meta_p.exists() and vec_p.exists():
        if json.loads(meta_p.read_text()).get("fingerprint") == _fingerprint(chunks):
            return np.load(vec_p)
    return build_artifacts(chunks)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = {c.id: c for c in chunks}
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        self.client.upload_collection(
            COLLECTION,
            vectors=vectors,
            ids=[c.id for c in chunks],
            payload=[{"page": c.page, "section": c.section} for c in chunks],
        )

    def dense(self, query: str, k: int = 5) -> list[Hit]:
        qv = embed_queries([query])[0].tolist()
        res = self.client.query_points(COLLECTION, query=qv, limit=k).points
        return [Hit(self.chunks[int(p.id)], p.score) for p in res]

    def hybrid(self, query: str, k: int = 5) -> list[Hit]:
        """YOUR CODE (experiment 2): add BM25 via FastEmbed sparse vectors and fuse (e.g. RRF)."""
        raise NotImplementedError("hybrid search is yours to write")

    def rerank(self, query: str, hits: list[Hit], k: int = 5) -> list[Hit]:
        """YOUR CODE (experiment 3): only if tests support it; it likely costs a second model request."""
        raise NotImplementedError("reranking is yours to write")


@lru_cache(maxsize=1)
def get_index() -> Index:
    chunks = chunk(load_pages())
    return Index(chunks, load_vectors(chunks))


def search(query: str, k: int = 5, mode: str = "dense") -> list[Hit]:
    idx = get_index()
    if mode == "dense":
        return idx.dense(query, k)
    if mode == "hybrid":
        return idx.hybrid(query, k)
    if mode == "rerank":
        return idx.rerank(query, idx.hybrid(query, max(k * 4, 20)), k)
    raise ValueError(f"unknown mode {mode!r}")
