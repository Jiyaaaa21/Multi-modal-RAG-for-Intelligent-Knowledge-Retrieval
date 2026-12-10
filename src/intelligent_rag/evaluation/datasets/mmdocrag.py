"""Loader for MMDocRAG (Dong et al., NeurIPS 2025 Datasets and Benchmarks).

Each MMDocRAG question comes with 15 or 20 candidate quotes (text passages,
tables and images) and a list of gold quotes. We use it in two settings:

* CANDIDATES: rank the question's own 15/20 quotes. This matches the
  benchmark's quote-selection setup, so results compare with the paper.
* DOCUMENT: rank every quote we know from the question's document, pooled
  from the candidate lists of all questions about that document. This is
  closer to real retrieval. It is our construction, so the paper must say so.

A quote is identified by (document, page, layout block), which is unique
across the dataset, so pooled quotes never collide.

Data: https://github.com/MMDocRAG/MMDocRAG (CC BY-NC 4.0, research use only).
"""

from __future__ import annotations

import json
import logging
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from intelligent_rag.evaluation.datasets.base import Benchmark, EvalQuery
from intelligent_rag.schema import Element, ElementType

logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/MMDocRAG/MMDocRAG/main/dataset/"
HF_REPO_ID = "MMDocIR/MMDocRAG"  # images.zip (about 2.2 GB) lives on Hugging Face
SPLITS = ("dev", "evaluation")
QUOTE_COUNTS = (15, 20)
ALL_FILES = tuple(f"{split}_{count}.jsonl" for split in SPLITS for count in QUOTE_COUNTS)

_QUOTE_TYPES = {
    "text": ElementType.TEXT,
    "table": ElementType.TABLE,
    "image": ElementType.FIGURE,
}


def download_mmdocrag(data_dir: Path) -> None:
    """Download the four annotation files (about 115 MB) if they are missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for file_name in ALL_FILES:
        target = data_dir / file_name
        if target.exists():
            continue
        logger.info("Downloading %s", file_name)
        urllib.request.urlretrieve(BASE_URL + file_name, target)


def download_mmdocrag_images(zip_dir: Path, extract_dir: Path) -> Path:
    """Download images.zip into ``zip_dir`` and unpack it into ``extract_dir``.

    The two folders can differ on purpose. On Colab, keep the zip on Drive so
    it is downloaded once, but unpack to the local disk: writing thousands of
    small files to Drive is very slow. Returns the folder that image paths
    (such as "images/doc_image4.jpg") are relative to.
    """
    from huggingface_hub import hf_hub_download

    if (extract_dir / "images").is_dir():
        return extract_dir

    logger.info("Fetching images.zip from %s", HF_REPO_ID)
    zip_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="images.zip",
        repo_type="dataset",
        local_dir=zip_dir,
    )

    logger.info("Unpacking images to %s", extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    if not (extract_dir / "images").is_dir():
        raise RuntimeError(f"Expected an 'images' folder inside {extract_dir} after unpacking")
    return extract_dir


def load_mmdocrag(data_dir: Path, split: str = "evaluation", num_quotes: int = 20) -> Benchmark:
    """Load one split's questions, with the corpus pooled from all four files.

    The corpus uses every file because it is document content, not labels:
    a quote seen in a dev question is still part of the same document when
    an evaluation question is asked about it. Gold labels only ever come
    from the chosen split.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
    if num_quotes not in QUOTE_COUNTS:
        raise ValueError(f"num_quotes must be one of {QUOTE_COUNTS}, got {num_quotes}")

    elements: dict[str, Element] = {}
    for file_name in ALL_FILES:
        path = data_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run download_mmdocrag() first.")
        for record in _read_jsonl(path):
            for quote in _quotes(record):
                element = _quote_to_element(record["doc_name"], quote)
                elements.setdefault(element.element_id, element)

    queries = [
        _record_to_query(record, split)
        for record in _read_jsonl(data_dir / f"{split}_{num_quotes}.jsonl")
    ]

    benchmark = Benchmark(name=f"mmdocrag-{split}-{num_quotes}", queries=queries, elements=elements)
    logger.info("Loaded %s", benchmark.describe())
    return benchmark


def quote_element_id(doc_name: str, quote: dict[str, Any]) -> str:
    """Element id for a quote. MMDocRAG pages are 0-based; ours are 1-based."""
    return Element.make_id(doc_name, quote["page_id"] + 1, quote["layout_id"])


def _quote_to_element(doc_name: str, quote: dict[str, Any]) -> Element:
    element_type = _QUOTE_TYPES.get(quote["type"])
    if element_type is None:
        raise ValueError(f"Unknown MMDocRAG quote type: {quote['type']}")

    is_text = element_type is ElementType.TEXT
    return Element(
        element_id=quote_element_id(doc_name, quote),
        doc_id=doc_name,
        page_number=quote["page_id"] + 1,
        element_type=element_type,
        reading_order=quote["layout_id"],
        # Images and tables are represented by MMDocRAG's VLM descriptions.
        text=quote["text"] if is_text else quote.get("img_description", ""),
        image_path=None if is_text else quote.get("img_path"),
        metadata={"source": "mmdocrag", "quote_type": quote["type"]},
    )


def _record_to_query(record: dict[str, Any], split: str) -> EvalQuery:
    doc_name = record["doc_name"]
    local_to_global = {q["quote_id"]: quote_element_id(doc_name, q) for q in _quotes(record)}

    return EvalQuery(
        query_id=f"mmdocrag-{split}-{record['q_id']}",
        question=record["question"],
        doc_id=doc_name,
        gold_ids=frozenset(local_to_global[quote_id] for quote_id in record["gold_quotes"]),
        candidate_ids=tuple(local_to_global.values()),
        metadata={
            "question_type": record.get("question_type"),
            "evidence_modalities": record.get("evidence_modality_type", []),
            "domain": record.get("domain"),
            "answer_short": record.get("answer_short"),
        },
    )


def _quotes(record: dict[str, Any]) -> list[dict[str, Any]]:
    return record["text_quotes"] + record["img_quotes"]


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
