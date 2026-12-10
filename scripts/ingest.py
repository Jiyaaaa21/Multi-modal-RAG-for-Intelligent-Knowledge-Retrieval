"""Parse PDFs into Documents and render their images.

Usage:
    python scripts/ingest.py --input data/raw
    python scripts/ingest.py --input paper.pdf --max-pages 5
    python scripts/ingest.py --input /content/drive/MyDrive/pdfs \
                             --output /content/drive/MyDrive/processed

Each PDF gets its own folder named after its doc_id:

    <output>/<doc_id>/document.json   our Document (elements, boxes, sections)
    <output>/<doc_id>/docling.json    Docling's raw output, kept for debugging
    <output>/<doc_id>/pages/          one PNG per page
    <output>/<doc_id>/crops/          one PNG per figure and table

PDFs that already have a document.json are skipped, so an interrupted Colab
run can be restarted without redoing finished files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from intelligent_rag.config import load_config
from intelligent_rag.ingestion.parser import build_converter, parse_pdf
from intelligent_rag.ingestion.renderer import render_document_images
from intelligent_rag.schema import make_doc_id

logger = logging.getLogger("ingest")


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    overrides = {"ingestion": {"max_pages": args.max_pages}} if args.max_pages else None
    config = load_config(args.experiment, overrides=overrides)

    input_path = args.input or config.paths.raw_dir
    output_dir = args.output or config.paths.processed_dir
    pdf_paths = _find_pdfs(input_path)
    if not pdf_paths:
        logger.error("No PDF files found in %s", input_path)
        return 1

    logger.info("Found %d PDF(s). Loading Docling models...", len(pdf_paths))
    converter = build_converter(config.ingestion)

    failures: list[str] = []
    for index, pdf_path in enumerate(pdf_paths, start=1):
        doc_dir = output_dir / make_doc_id(pdf_path)
        if (doc_dir / "document.json").exists() and not args.force:
            logger.info(
                "[%d/%d] Skipping %s (already processed)", index, len(pdf_paths), pdf_path.name
            )
            continue

        logger.info("[%d/%d] %s", index, len(pdf_paths), pdf_path.name)
        started = time.perf_counter()
        try:
            document, docling_doc = parse_pdf(pdf_path, config.ingestion, converter)
            document = render_document_images(
                pdf_path, document, doc_dir, dpi=config.ingestion.render_dpi
            )
            document.save(doc_dir / "document.json")
            (doc_dir / "docling.json").write_text(
                json.dumps(docling_doc.export_to_dict()), encoding="utf-8"
            )
        except Exception:
            # One bad PDF should not stop a long batch run.
            logger.exception("Failed to ingest %s", pdf_path.name)
            failures.append(pdf_path.name)
            continue

        logger.info("Done in %.1fs -> %s", time.perf_counter() - started, doc_dir)

    if failures:
        logger.warning("%d file(s) failed: %s", len(failures), ", ".join(failures))
    return 1 if failures else 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse PDFs into Documents.")
    parser.add_argument("--input", type=Path, help="A PDF file or a folder of PDFs.")
    parser.add_argument("--output", type=Path, help="Where processed documents go.")
    parser.add_argument("--experiment", help="Experiment config name, e.g. b4_hybrid.")
    parser.add_argument("--max-pages", type=int, help="Only parse the first N pages.")
    parser.add_argument("--force", action="store_true", help="Re-process existing files.")
    return parser.parse_args()


def _find_pdfs(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() == ".pdf" else []
    return sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pdf")


if __name__ == "__main__":
    sys.exit(main())
