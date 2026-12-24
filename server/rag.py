"""
The retrieval tools' engine (server side).

Class Lesson 11 rag.py, changed for the project:
 - it LOADS the index that ingest.py saved (index/), instead of embedding on startup;
 - one index for all collections; each tool picks its collections with a filter;
 - results carry "source", so the model can cite the document;
 - manager_playbook chunks are NEVER returned for now (fail closed).
   Topic 9 opens them for callers who manage someone.
"""

import functools
import json

import faiss
import numpy as np

from ingest import INDEX_DIR, embed_text

TOP_K = 4


@functools.lru_cache(maxsize=1)
def _load():
    """Read index.faiss + metadata.json once. Row i <-> chunks[i]."""
    index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
    meta = json.loads((INDEX_DIR / "metadata.json").read_text(encoding="utf-8"))
    return index, meta["chunks"]


def warm_index() -> int:
    """Load the index now (called at server startup). Returns the chunk count."""
    return len(_load()[1])


def allowed(chunk: dict, collections: list[str]) -> bool:
    """The access rule, in ONE place. For now: no manager chunks for anyone."""
    if chunk["audience"] == "manager":
        return False
    return chunk["collection"] in collections


def search(query: str, collections: list[str], k: int = TOP_K) -> list[dict]:
    """Top-k chunks from the given collections, best first.

    PRE-filter (Lesson 6): FAISS only scores rows whose ids we allow, so a
    blocked chunk can never reach the model.
    """
    index, chunks = _load()
    ids = [i for i, chunk in enumerate(chunks) if allowed(chunk, collections)]
    if not ids:
        return []
    params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.array(ids, dtype="int64")))
    qvec = np.array([embed_text(query)], dtype="float32")
    scores, rows = index.search(qvec, min(k, len(ids)), params=params)
    return [
        {"source": chunks[i]["source"], "score": round(float(s), 3), "text": chunks[i]["text"]}
        for s, i in zip(scores[0], rows[0])
        if i != -1
    ]