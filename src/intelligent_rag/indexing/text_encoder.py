"""Dense text retrieval (baseline B2).

Elements and queries are embedded with a sentence encoder and compared by
cosine similarity. Images take part through their text: MMDocRAG's VLM
descriptions, or captions for our own parsed documents.

Embedding a large corpus takes a while, so embeddings are cached on disk,
keyed by model name and corpus contents. Re-running an experiment on Colab
then skips straight to scoring.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from intelligent_rag.retrieval.base import Retriever, ScoredElement, top_k_from_scores
from intelligent_rag.runtime import resolve_device
from intelligent_rag.schema import Element

logger = logging.getLogger(__name__)


class TextEncoder(Protocol):
    """Anything that turns texts into vectors; matches SentenceTransformer.encode."""

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray: ...


def load_sentence_encoder(model_name: str, device: str = "auto") -> TextEncoder:
    """Load a sentence-transformers model, picking the GPU when one is available."""
    from sentence_transformers import SentenceTransformer

    device = resolve_device(device)
    logger.info("Loading %s on %s", model_name, device)
    return SentenceTransformer(model_name, device=device)


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(
        self,
        encoder: TextEncoder,
        model_name: str,
        query_prefix: str = "",
        batch_size: int = 32,
        cache_dir: Path | None = None,
    ) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._embeddings: np.ndarray | None = None
        self._element_ids: list[str] = []
        self._position: dict[str, int] = {}

    def index(self, elements: Sequence[Element]) -> None:
        if not elements:
            raise ValueError("Cannot build a dense index from zero elements")

        self._element_ids = [element.element_id for element in elements]
        self._position = {element_id: i for i, element_id in enumerate(self._element_ids)}
        texts = [element.text for element in elements]

        cache_path = self._cache_path(texts)
        if cache_path is not None and cache_path.exists():
            logger.info("Loading cached embeddings from %s", cache_path)
            self._embeddings = np.load(cache_path)
            self.build_seconds = _read_build_seconds(cache_path)
            return

        logger.info("Embedding %d elements with %s", len(texts), self.model_name)
        started = time.perf_counter()
        self._embeddings = self._encode(texts, show_progress_bar=True)
        self.build_seconds = time.perf_counter() - started

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, self._embeddings)
            metadata = {"model": self.model_name, "build_seconds": self.build_seconds}
            cache_path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        if self._embeddings is None:
            raise RuntimeError("Call index() before search()")

        query_vector = self._encode([self.query_prefix + query])[0]

        if allowed_ids is None:
            candidate_ids = self._element_ids
            candidate_vectors = self._embeddings
        else:
            candidate_ids = [i for i in allowed_ids if i in self._position]
            candidate_vectors = self._embeddings[[self._position[i] for i in candidate_ids]]

        # Vectors are normalised, so the dot product is the cosine similarity.
        scores = candidate_vectors @ query_vector
        return top_k_from_scores(candidate_ids, scores, top_k)

    def _encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
        vectors = self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _cache_path(self, texts: list[str]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        for element_id, text in zip(self._element_ids, texts, strict=True):
            digest.update(element_id.encode("utf-8"))
            digest.update(text.encode("utf-8"))
        safe_model = self.model_name.replace("/", "__")
        return self.cache_dir / "embeddings" / f"{safe_model}_{digest.hexdigest()[:16]}.npy"


def _read_build_seconds(cache_path: Path) -> float | None:
    """Build time saved next to the cache. Caches made before this existed return None."""
    metadata_path = cache_path.with_suffix(".json")
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text(encoding="utf-8")).get("build_seconds")
