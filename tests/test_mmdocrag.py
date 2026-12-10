"""MMDocRAG loader tests on a tiny hand-made copy of the file format."""

from __future__ import annotations

import json

import pytest

from intelligent_rag.evaluation.datasets.base import SearchSetting
from intelligent_rag.evaluation.datasets.mmdocrag import ALL_FILES, load_mmdocrag
from intelligent_rag.schema import ElementType


def _text(quote_id, page, layout, text):
    return {
        "quote_id": quote_id,
        "type": "text",
        "text": text,
        "page_id": page,
        "layout_id": layout,
    }


def _image(quote_id, page, layout, kind="image"):
    return {
        "quote_id": quote_id,
        "type": kind,
        "img_path": f"images/{quote_id}.jpg",
        "img_description": f"A chart for {quote_id}",
        "page_id": page,
        "layout_id": layout,
    }


def _record(q_id, text_quotes, img_quotes, gold):
    return {
        "q_id": q_id,
        "doc_name": "report",
        "domain": "Research report",
        "question": f"Question {q_id}?",
        "evidence_modality_type": ["chart"],
        "question_type": "Descriptive",
        "text_quotes": text_quotes,
        "img_quotes": img_quotes,
        "gold_quotes": gold,
        "answer_short": "42",
        "answer_interleaved": "42",
    }


@pytest.fixture
def data_dir(tmp_path):
    """Two questions about one document; their quote ids are local to each question."""
    eval_record = _record(
        0,
        [_text("text1", 0, 1, "Revenue rose."), _text("text2", 2, 5, "Costs fell.")],
        [_image("image1", 1, 3, kind="table")],
        gold=["text1", "image1"],
    )
    dev_record = _record(
        7,
        [_text("text1", 4, 2, "Outlook is stable.")],
        [_image("image1", 1, 3, kind="table")],  # same quote as above, different question
        gold=["text1"],
    )
    for file_name in ALL_FILES:
        record = eval_record if file_name.startswith("evaluation") else dev_record
        (tmp_path / file_name).write_text(json.dumps(record) + "\n", encoding="utf-8")
    return tmp_path


def test_corpus_pools_quotes_across_files(data_dir):
    benchmark = load_mmdocrag(data_dir, split="evaluation")
    # 2 text + 1 table from the evaluation record, 1 new text from dev.
    assert len(benchmark.elements) == 4


def test_gold_ids_map_to_global_element_ids(data_dir):
    query = load_mmdocrag(data_dir, split="evaluation").queries[0]
    assert query.gold_ids == {"report:p1:e1", "report:p2:e3"}


def test_quote_types_and_text(data_dir):
    benchmark = load_mmdocrag(data_dir, split="evaluation")
    table = benchmark.elements["report:p2:e3"]
    assert table.element_type is ElementType.TABLE
    assert table.text == "A chart for image1"
    assert table.image_path == "images/image1.jpg"


def test_search_settings(data_dir):
    benchmark = load_mmdocrag(data_dir, split="evaluation")
    query = benchmark.queries[0]
    assert len(benchmark.search_space(query, SearchSetting.CANDIDATES)) == 3
    assert len(benchmark.search_space(query, SearchSetting.DOCUMENT)) == 4


def test_missing_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_mmdocrag"):
        load_mmdocrag(tmp_path)
