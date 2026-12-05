"""Index + search: dense, BM25, hybrid (RRF fusion).

Memory design (Render free: 512 MB): chunk vectors (dense and BM25) are computed
once at build time (`python scripts/build_index.py`) and stored in data/index/.
At runtime only the query is embedded (FastEmbed, on the server, no OpenRouter
request), so an answer costs exactly one model request. If the stored index is
missing or stale (chunking changed) it is rebuilt on the fly, in small batches
to cap the memory spike.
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
SPARSE_MODEL = "Qdrant/bm25"
PREFETCH = 20  # candidates taken from each retriever before fusion


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embedding_model)


@lru_cache(maxsize=1)
def _sparse_embedder():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(SPARSE_MODEL)


def embed_query(text: str) -> list[float]:
    return next(iter(_embedder().query_embed([text]))).astype(np.float32).tolist()


def sparse_query(text: str) -> models.SparseVector:
    e = next(iter(_sparse_embedder().query_embed(text)))
    return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())


def _fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256(f"{settings.embedding_model}|{SPARSE_MODEL}".encode())
    for c in chunks:
        h.update(f"{c.id}|{c.page}|{c.section}|{c.kind}|{c.text}".encode())
    return h.hexdigest()


def build_artifacts(chunks: list[Chunk]) -> tuple[np.ndarray, list[dict]]:
    texts = [c.embed_text for c in chunks]
    vecs = np.array(list(_embedder().embed(texts, batch_size=EMBED_BATCH)), dtype=np.float32)
    sparse = [
        {"i": e.indices.tolist(), "v": e.values.tolist()} for e in _sparse_embedder().embed(texts, batch_size=EMBED_BATCH)
    ]
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vecs)
    (INDEX_DIR / "sparse.json").write_text(json.dumps(sparse))
    (INDEX_DIR / "meta.json").write_text(
        json.dumps({"fingerprint": _fingerprint(chunks), "model": settings.embedding_model})
    )
    return vecs, sparse


def load_vectors(chunks: list[Chunk]) -> tuple[np.ndarray, list[dict]]:
    meta_p, vec_p, sp_p = INDEX_DIR / "meta.json", INDEX_DIR / "vectors.npy", INDEX_DIR / "sparse.json"
    if meta_p.exists() and vec_p.exists() and sp_p.exists():
        if json.loads(meta_p.read_text()).get("fingerprint") == _fingerprint(chunks):
            return np.load(vec_p), json.loads(sp_p.read_text())
    return build_artifacts(chunks)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, sparse: list[dict]):
        self.chunks = {c.id: c for c in chunks}
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            COLLECTION,
            vectors_config={"dense": models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.upload_points(
            COLLECTION,
            [
                models.PointStruct(
                    id=c.id,
                    vector={"dense": vectors[i].tolist(), "bm25": models.SparseVector(indices=sparse[i]["i"], values=sparse[i]["v"])},
                    payload={"page": c.page, "section": c.section},
                )
                for i, c in enumerate(chunks)
            ],
        )

    def _hits(self, points) -> list[Hit]:
        return [Hit(self.chunks[int(p.id)], p.score) for p in points]

    def dense(self, query: str, k: int = 5) -> list[Hit]:
        res = self.client.query_points(COLLECTION, query=embed_query(query), using="dense", limit=k).points
        return self._hits(res)

    def bm25(self, query: str, k: int = 5) -> list[Hit]:
        res = self.client.query_points(COLLECTION, query=sparse_query(query), using="bm25", limit=k).points
        return self._hits(res)

    def hybrid(self, query: str, k: int = 5) -> list[Hit]:
        """Dense + BM25, fused with reciprocal rank fusion (RRF)."""
        res = self.client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=embed_query(query), using="dense", limit=PREFETCH),
                models.Prefetch(query=sparse_query(query), using="bm25", limit=PREFETCH),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
        ).points
        return self._hits(res)


@lru_cache(maxsize=1)
def get_index() -> Index:
    chunks = chunk(load_pages())
    vectors, sparse = load_vectors(chunks)
    return Index(chunks, vectors, sparse)


def search(query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
    idx = get_index()
    if mode == "dense":
        return idx.dense(query, k)
    if mode == "bm25":
        return idx.bm25(query, k)
    if mode == "hybrid":
        return idx.hybrid(query, k)
    raise ValueError(f"unknown mode {mode!r}")
