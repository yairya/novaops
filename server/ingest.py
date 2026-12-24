"""Ingest the NovaOps documents: load -> chunk -> embed -> store.

Class Lesson 6 ingest.py, widened from one folder to all of data/documents/.
The project change: every chunk keeps WHERE it came from (source, collection)
and its front matter (audience, last_updated). Retrieval filters on audience
later (topic 9), and answers cite the source. You cannot filter on metadata
you dropped at ingest.

Run once (and again after changing the corpus or chunking):
    uv run python server/ingest.py
"""

import json
import os
from pathlib import Path

import boto3
import faiss
import numpy as np
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "documents"
INDEX_DIR = ROOT / "index"

CHUNK_WORDS = 250  # max words per chunk
OVERLAP_WORDS = 50  # words shared between consecutive chunks

client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
EMBEDDING_MODEL_ID = os.environ.get("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")


def split_front_matter(text: str) -> tuple[dict, str]:
    """Split '---\\nkey: value\\n---\\nbody' into ({key: value}, body).
    Most documents have no front matter: then return ({}, text)."""
    if not text.startswith("---"):
        return {}, text
    _, header, body = text.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_documents() -> list[dict]:
    """One dict per .md file: its body text plus where it came from."""
    documents = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        meta, body = split_front_matter(path.read_text(encoding="utf-8"))
        documents.append({
            "source": path.relative_to(DOCS_DIR).as_posix(),  # e.g. policies/equipment_policy.md
            "collection": path.parent.name,                    # e.g. policies
            "audience": meta.get("audience"),                  # "all", "manager", or None
            "last_updated": meta.get("last_updated"),
            "text": body,
        })
    print(f"Loaded {len(documents)} documents")
    return documents


def chunk_document(text: str) -> list[str]:
    """Same as class: a CHUNK_WORDS window, stepping CHUNK_WORDS - OVERLAP_WORDS."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
        start += CHUNK_WORDS - OVERLAP_WORDS
    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Each chunk is a dict: the chunk text + a copy of its document's metadata."""
    chunks = []
    for doc in documents:
        meta = {key: value for key, value in doc.items() if key != "text"}
        for text in chunk_document(doc["text"]):
            chunks.append({**meta, "text": text})
    print(f"Chunked {len(documents)} documents -> {len(chunks)} chunks")
    return chunks


def embed_text(text: str) -> list[float]:
    """One Titan call. normalize=True, so inner product == cosine similarity."""
    response = client.invoke_model(
        modelId=EMBEDDING_MODEL_ID,
        body=json.dumps({"inputText": text, "dimensions": 1024, "normalize": True}),
    )
    return json.loads(response["body"].read())["embedding"]


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    embeddings = []
    for i, chunk in enumerate(chunks, start=1):
        embeddings.append(embed_text(chunk["text"]))
        if i % 50 == 0 or i == len(chunks):
            print(f"  embedded {i}/{len(chunks)}")
    return np.array(embeddings, dtype="float32")


def save_index(vectors: np.ndarray, chunks: list[dict]) -> None:
    """Row i in index.faiss <-> chunks[i] in metadata.json."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    (INDEX_DIR / "metadata.json").write_text(
        json.dumps({"embedding_model": EMBEDDING_MODEL_ID, "chunks": chunks}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved FAISS index ({index.ntotal} vectors) to {INDEX_DIR}")


def main() -> None:
    documents = load_documents()
    chunks = chunk_documents(documents)
    vectors = embed_chunks(chunks)
    save_index(vectors, chunks)


if __name__ == "__main__":
    main()