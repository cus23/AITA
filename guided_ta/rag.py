"""Knowledge base loading, chunking and TF-IDF retrieval."""
from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK_CHARS = 600
OVERLAP_CHARS = 100
MIN_SCORE = 0.02


def chunk_text(text: str, source: str) -> list[dict]:
    """Split on Markdown headings, then cut long sections into overlapping windows."""
    chunks, heading, buf = [], "", []

    def flush():
        body = "\n".join(buf).strip()
        start = 0
        while start < len(body):
            chunks.append({"source": source, "heading": heading,
                           "text": body[start:start + CHUNK_CHARS]})
            if start + CHUNK_CHARS >= len(body):
                break
            start += CHUNK_CHARS - OVERLAP_CHARS

    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            flush()
            buf = []
            heading = line.lstrip("# ").strip()
        else:
            buf.append(line)
    flush()
    return chunks


def load_knowledge(folder: Path) -> list[dict]:
    chunks = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            chunks += chunk_text(path.read_text(encoding="utf-8"), path.name)
    return chunks


def retrieve(question: str, chunks: list[dict], k: int) -> list[dict]:
    """Return up to k chunks, each with a cosine similarity `score`.

    Character n-grams need no word segmentation, so mixed-language notes also work.
    """
    if not chunks:
        return []
    docs = [f"{c['heading']}\n{c['text']}" for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    matrix = vectorizer.fit_transform(docs)
    scores = cosine_similarity(vectorizer.transform([question]), matrix).ravel()
    order = scores.argsort()[::-1][:k]
    return [dict(chunks[i], score=float(scores[i])) for i in order if scores[i] > MIN_SCORE]
