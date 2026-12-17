"""Hybrid local retriever combining BM25 lexical scoring and TF-IDF cosine similarity."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """Tokenize mixed English words and Chinese characters cleanly without external deps."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class SearchHit:
    chunk: DocumentChunk
    bm25_score: float
    cosine_score: float
    hybrid_score: float


def chunk_markdown(source: str, content: str, max_chars: int = 360, overlap: int = 60) -> list[DocumentChunk]:
    """Split a markdown document into overlapping chunks aligned to paragraph boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    chunks: list[DocumentChunk] = []
    buffer = ""
    idx = 0

    for para in paragraphs:
        if len(buffer) + len(para) + 1 <= max_chars:
            buffer = f"{buffer}\n{para}".strip()
        else:
            if buffer:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source}#{idx}",
                        source=source,
                        text=buffer,
                        tokens=tuple(tokenize(buffer)),
                    )
                )
                idx += 1
            tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
            buffer = f"{tail}\n{para}".strip() if tail else para

    if buffer:
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}#{idx}",
                source=source,
                text=buffer,
                tokens=tuple(tokenize(buffer)),
            )
        )
    return chunks


class HybridRetriever:
    """In-memory hybrid BM25 + TF-IDF cosine retriever for local enterprise knowledge bases."""

    def __init__(self, chunks: Iterable[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_count = len(self.chunks)
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.avg_len = 0.0

        total_len = 0
        for ch in self.chunks:
            tf = Counter(ch.tokens)
            self.term_freqs.append(tf)
            total_len += len(ch.tokens)
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_len = (total_len / self.doc_count) if self.doc_count else 0.0
        self.idf = {
            term: math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.doc_freqs.items()
        }
        self.tfidf_norms = [self._compute_tfidf_norm(tf) for tf in self.term_freqs]

    def _compute_tfidf_norm(self, tf: Counter[str]) -> float:
        sq = 0.0
        for term, count in tf.items():
            w = (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            sq += w * w
        return math.sqrt(sq)

    @classmethod
    def from_directory(cls, kb_dir: str | Path, max_chars: int = 360) -> "HybridRetriever":
        root = Path(kb_dir)
        all_chunks: list[DocumentChunk] = []
        for path in sorted(root.rglob("*.md")):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8")
            all_chunks.extend(chunk_markdown(rel, text, max_chars=max_chars))
        return cls(all_chunks)

    def search(self, query: str, top_k: int = 3, bm25_weight: float = 0.6) -> list[SearchHit]:
        if not self.chunks or not query.strip():
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        q_vec = {
            term: (1.0 + math.log(cnt)) * self.idf.get(term, 0.0)
            for term, cnt in q_tf.items()
            if term in self.idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))

        raw_bm25: list[float] = []
        raw_cos: list[float] = []

        for idx, ch in enumerate(self.chunks):
            tf = self.term_freqs[idx]
            doc_len = len(ch.tokens)
            bm25 = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * (doc_len / max(self.avg_len, 1e-9)))
                bm25 += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
            raw_bm25.append(bm25)

            dot = 0.0
            for term, q_w in q_vec.items():
                if term in tf:
                    d_w = (1.0 + math.log(tf[term])) * self.idf.get(term, 0.0)
                    dot += q_w * d_w
            denom_cos = q_norm * self.tfidf_norms[idx]
            cos = (dot / denom_cos) if denom_cos > 0 else 0.0
            raw_cos.append(cos)

        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
        hits: list[SearchHit] = []
        for idx, ch in enumerate(self.chunks):
            norm_bm25 = (raw_bm25[idx] / max_bm25) if max_bm25 > 0 else 0.0
            cos = raw_cos[idx]
            hybrid = bm25_weight * norm_bm25 + (1.0 - bm25_weight) * cos
            if hybrid > 0:
                hits.append(
                    SearchHit(
                        chunk=ch,
                        bm25_score=round(raw_bm25[idx], 4),
                        cosine_score=round(cos, 4),
                        hybrid_score=round(hybrid, 4),
                    )
                )

        hits.sort(key=lambda h: h.hybrid_score, reverse=True)
        return hits[:top_k]
