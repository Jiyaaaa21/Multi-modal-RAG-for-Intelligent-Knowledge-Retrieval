"""Visual retrieval with ColQwen (baseline B3).

Instead of searching an image through its text description, ColQwen embeds
the image itself. Each image becomes many vectors (one per image patch) and
each query becomes one vector per token. A query matches an image through
late interaction, "MaxSim" (Khattab and Zaharia, 2020; Faysse et al., 2025):

    score(q, p) = sum over query tokens i of  max over image patches j of  q_i . p_j

Only elements with an image (figures, tables, pages) are indexed. Text
elements are never returned by this retriever, so on its own it is judged
mainly by visual recall; fused with text retrievers it covers everything.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from tqdm import tqdm

from intelligent_rag.retrieval.base import Retriever, ScoredElement, top_k_from_scores
from intelligent_rag.runtime import resolve_device
from intelligent_rag.schema import Element

if TYPE_CHECKING:
    from PIL.Image import Image

logger = logging.getLogger(__name__)


class MultiVectorEncoder(Protocol):
    """Turns images and queries into lists of (num_vectors, dim) arrays."""

    def encode_images(self, images: list[Image]) -> list[np.ndarray]: ...

    def encode_queries(self, queries: list[str]) -> list[np.ndarray]: ...


def maxsim(query: np.ndarray, passage: np.ndarray) -> float:
    """Late-interaction score between one query and one image."""
    return float((query @ passage.T).max(axis=1).sum())


class ColQwenEncoder:
    """ColQwen2.5 wrapped behind the MultiVectorEncoder interface."""

    def __init__(self, model_name: str, device: str = "auto", max_visual_tokens: int = 768):
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        device = resolve_device(device)
        self._torch = torch
        self.model = ColQwen2_5.from_pretrained(
            model_name,
            dtype=_pick_dtype(torch, device),
            device_map=device,
        ).eval()
        # Caps how many patches a large image is split into, which bounds memory.
        self.processor = ColQwen2_5_Processor.from_pretrained(
            model_name, max_num_visual_tokens=max_visual_tokens
        )
        logger.info("Loaded %s on %s", model_name, device)

    def encode_images(self, images: list[Image]) -> list[np.ndarray]:
        return self._encode(self.processor.process_images(images))

    def encode_queries(self, queries: list[str]) -> list[np.ndarray]:
        return self._encode(self.processor.process_queries(queries))

    def _encode(self, batch) -> list[np.ndarray]:
        batch = batch.to(self.model.device)
        with self._torch.inference_mode():
            embeddings = self.model(**batch)
        # Batches are padded to the longest item; keep only the real vectors.
        masks = batch["attention_mask"].bool()
        return [
            embedding[mask].to(self._torch.float16).cpu().numpy()
            for embedding, mask in zip(embeddings, masks, strict=True)
        ]


def _pick_dtype(torch, device: str):
    """bfloat16 on recent GPUs, float16 on older ones such as Colab's T4, float32 on CPU."""
    if device != "cuda":
        return torch.float32
    major_version, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major_version >= 8 else torch.float16


class VisualRetriever(Retriever):
    name = "colqwen"

    def __init__(
        self,
        encoder: MultiVectorEncoder,
        model_name: str,
        image_root: Path,
        batch_size: int = 4,
        cache_dir: Path | None = None,
    ) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.image_root = image_root
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self._vectors: dict[str, np.ndarray] = {}

    def index(self, elements: Sequence[Element]) -> None:
        visual = [e for e in elements if e.element_type.is_visual and e.image_path]
        if not visual:
            raise ValueError("No elements with images to index")

        cache_path = self._cache_path(visual)
        if cache_path is not None and _with_extension(cache_path, ".json").exists():
            self._load_cache(cache_path)
            return

        started = time.perf_counter()
        self._vectors = self._encode_all(visual)
        self.build_seconds = time.perf_counter() - started

        if cache_path is not None:
            self._save_cache(cache_path)

    def search(
        self,
        query: str,
        top_k: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[ScoredElement]:
        if not self._vectors:
            raise RuntimeError("Call index() before search()")

        candidate_ids = [
            element_id
            for element_id in (allowed_ids if allowed_ids is not None else self._vectors)
            if element_id in self._vectors
        ]
        if not candidate_ids:
            return []

        query_vectors = self.encoder.encode_queries([query])[0].astype(np.float32)
        scores = [maxsim(query_vectors, self._vectors[i].astype(np.float32)) for i in candidate_ids]
        return top_k_from_scores(candidate_ids, scores, top_k)

    def _encode_all(self, elements: list[Element]) -> dict[str, np.ndarray]:
        from PIL import Image

        vectors: dict[str, np.ndarray] = {}
        missing = 0
        for start in tqdm(range(0, len(elements), self.batch_size), desc="Embedding images"):
            batch_ids, batch_images = [], []
            for element in elements[start : start + self.batch_size]:
                path = self.image_root / element.image_path
                if not path.exists():
                    missing += 1
                    continue
                with Image.open(path) as image:
                    batch_images.append(image.convert("RGB"))
                batch_ids.append(element.element_id)

            if batch_images:
                encoded = self.encoder.encode_images(batch_images)
                vectors.update(zip(batch_ids, encoded, strict=True))

        if missing:
            logger.warning("%d of %d images were missing and skipped", missing, len(elements))
        logger.info("Embedded %d images", len(vectors))
        return vectors

    def _cache_path(self, elements: list[Element]) -> Path | None:
        if self.cache_dir is None:
            return None
        import hashlib

        digest = hashlib.sha256(self.model_name.encode("utf-8"))
        for element in elements:
            digest.update(element.element_id.encode("utf-8"))
            digest.update((element.image_path or "").encode("utf-8"))
        safe_model = self.model_name.replace("/", "__")
        return self.cache_dir / "visual" / f"{safe_model}_{digest.hexdigest()[:16]}"

    def _save_cache(self, path: Path) -> None:
        """Store all vectors in one array plus offsets: far faster on Drive than many files."""
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = list(self._vectors)
        lengths = [len(self._vectors[i]) for i in ids]
        np.save(_with_extension(path, ".npy"), np.concatenate([self._vectors[i] for i in ids]))
        metadata = {
            "model": self.model_name,
            "element_ids": ids,
            "lengths": lengths,
            "build_seconds": self.build_seconds,
        }
        _with_extension(path, ".json").write_text(json.dumps(metadata), encoding="utf-8")

    def _load_cache(self, path: Path) -> None:
        logger.info("Loading cached image embeddings from %s", path)
        metadata = json.loads(_with_extension(path, ".json").read_text(encoding="utf-8"))
        flat = np.load(_with_extension(path, ".npy"))
        offsets = np.cumsum([0, *metadata["lengths"]])
        self._vectors = {
            element_id: flat[offsets[i] : offsets[i + 1]]
            for i, element_id in enumerate(metadata["element_ids"])
        }
        self.build_seconds = metadata.get("build_seconds")


def _with_extension(path: Path, extension: str) -> Path:
    """Append an extension without treating dots in the name as one.

    ``Path.with_suffix`` would turn "colqwen2.5-v0.2_<hash>" into
    "colqwen2.5-v0.npy", silently dropping the hash.
    """
    return path.parent / f"{path.name}{extension}"
