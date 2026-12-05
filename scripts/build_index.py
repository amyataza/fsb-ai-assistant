"""Embed the chunks once and store vectors in data/index/ (run at Docker build time)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fsb_rag.chunking import chunk
from fsb_rag.ingest import load_pages
from fsb_rag.retrieval import build_artifacts

chunks = chunk(load_pages())
vecs, _ = build_artifacts(chunks)
print(f"indexed {len(chunks)} chunks, vectors {vecs.shape}")
