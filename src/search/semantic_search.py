"""
Search inside a transcript and return timestamped passages.

Two signals:
  lexical  TF-IDF over character n-grams of normalized Arabic (no model download)
  dense    sentence-transformers embeddings + FAISS (optional)
With both, the score is their weighted mean.
"""
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.utils.arabic import normalize_arabic

logger = logging.getLogger(__name__)

SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")
STOPWORDS = set(normalize_arabic(
    "ما ماذا من هو هي في عن على الى إلى هل كيف متى اين أين الذي التي هذا هذه و او أو ثم قال يقول "
    "the a an of in on to is are what who when where how about").split())


@dataclass
class TextChunk:
    chunk_id: int
    audio_file: str
    start_time: float
    end_time: float
    text: str
    language: str = "ar"


@dataclass
class SearchHit:
    rank: int
    chunk: TextChunk
    score: float


class ArabicEmbedder:
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                 device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    def embed(self, texts, **kwargs) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        texts = [texts] if isinstance(texts, str) else list(texts)
        return self._model.encode(texts, normalize_embeddings=True,
                                  convert_to_numpy=True).astype(np.float32)


def _strip_query(query: str) -> str:
    words = normalize_arabic(query).split()
    return " ".join(w for w in words if w not in STOPWORDS) or " ".join(words)


class SemanticSearchEngine:
    def __init__(self, embedder=None, index_type: str = "IndexFlatIP", dense_weight: float = 0.6):
        self.embedder = embedder
        self.index_type = index_type
        self.dense_weight = dense_weight
        self.chunks: List[TextChunk] = []
        self._vectorizer = None
        self._lexical = None
        self._embeddings = None

    # ── indexing ─────────────────────────────────────────────
    def index_transcript(self, asr_result, audio_file: str, min_chars: int = 5,
                         max_chars: int = 350, window: int = 2, overlap: int = 1) -> int:
        """
        Whisper segments often cut sentences in half, so each passage is a sliding
        window of `window` consecutive sentences with `overlap` shared between neighbours.
        """
        units = []  # (start, end, text, language)
        for seg in asr_result.segments:
            parts = [p for p in SENTENCE_END.split(seg.text.strip()) if p]
            total = sum(len(p) for p in parts) or 1
            t = seg.start
            for part in parts:
                end = t + (seg.end - seg.start) * len(part) / total
                units.append((t, end, part, seg.language))
                t = end

        new, step, i = [], max(window - overlap, 1), 0
        while i < len(units):
            group = units[i:i + window]
            while len(group) > 1 and sum(len(u[2]) + 1 for u in group) > max_chars:
                group = group[:-1]
            text = " ".join(u[2] for u in group)
            if len(text) >= min_chars:
                new.append(TextChunk(len(self.chunks) + len(new), audio_file,
                                     round(group[0][0], 2), round(group[-1][1], 2),
                                     text, group[0][3]))
            if i + len(group) >= len(units):
                break
            i += min(step, len(group))

        if new:
            self.chunks.extend(new)
            if self.embedder is not None:
                embs = self.embedder.embed([c.text for c in new])
                self._embeddings = embs if self._embeddings is None else np.vstack([self._embeddings, embs])
            self._fit_lexical()
        return len(new)

    def _fit_lexical(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self._lexical = self._vectorizer.fit_transform(
            [normalize_arabic(c.text) for c in self.chunks])

    # ── querying ─────────────────────────────────────────────
    def search(self, query: str, top_k: int = 5, min_score: float = 0.0,
               audio_file: Optional[str] = None, use_query_expansion: bool = True) -> List[SearchHit]:
        if not self.chunks or not normalize_arabic(query):
            return []
        q = _strip_query(query) if use_query_expansion else normalize_arabic(query)
        scores = (self._lexical @ self._vectorizer.transform([q]).T).toarray().ravel()

        if self.embedder is not None:
            import faiss
            index = faiss.IndexFlatIP(self._embeddings.shape[1])
            index.add(self._embeddings)
            sims, ids = index.search(self.embedder.embed([query]), len(self.chunks))
            dense = np.zeros(len(self.chunks))
            dense[ids[0]] = np.clip(sims[0], 0, 1)
            scores = self.dense_weight * dense + (1 - self.dense_weight) * scores

        hits = []
        for i in np.argsort(-scores, kind="stable"):
            chunk = self.chunks[i]
            if scores[i] < min_score or (audio_file and chunk.audio_file != audio_file):
                continue
            hits.append(SearchHit(len(hits) + 1, chunk, round(float(scores[i]), 4)))
            if len(hits) == top_k:
                break
        return hits

    def get_stats(self):
        return {"total_chunks": len(self.chunks),
                "mode": "hybrid" if self.embedder is not None else "lexical",
                "audio_files": sorted({c.audio_file for c in self.chunks})}

    def save(self, directory: str):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8")
        if self._embeddings is not None:
            np.save(d / "embeddings.npy", self._embeddings)

    @classmethod
    def load(cls, directory: str, embedder=None) -> "SemanticSearchEngine":
        d = Path(directory)
        engine = cls(embedder)
        engine.chunks = [TextChunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        if embedder is not None:
            path = d / "embeddings.npy"
            engine._embeddings = (np.load(path) if path.exists()
                                  else embedder.embed([c.text for c in engine.chunks]))
        engine._fit_lexical()
        return engine
