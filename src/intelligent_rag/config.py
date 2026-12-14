"""Configuration loading.

Every run starts from ``configs/default.yaml``. An experiment file only lists
the settings it changes, so the difference between two runs is easy to see.

Secrets never go in YAML. They are read from environment variables, which can
be kept in a local ``.env`` file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from intelligent_rag.schema import EdgeType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.yaml"


class StrictModel(BaseModel):
    """Base for config sections: a misspelt key raises an error instead of being ignored."""

    model_config = ConfigDict(extra="forbid")


class PathsConfig(StrictModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")
    results_dir: Path = Path("results")

    def anchored_at(self, root: Path) -> PathsConfig:
        """Return a copy where relative paths start from the project root."""
        resolved = {name: value if value.is_absolute() else root / value for name, value in self}
        return PathsConfig(**resolved)


class IngestionConfig(StrictModel):
    ocr_enabled: bool = True
    render_dpi: int = Field(default=144, ge=72, le=300)
    describe_figures: bool = False  # VLM descriptions cost GPU time, so off by default
    max_pages: int | None = None  # cap for quick tests; None means every page


class ModelsConfig(StrictModel):
    text_encoder: str = "BAAI/bge-m3"
    visual_encoder: str = "vidore/colqwen2.5-v0.2"
    reranker: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = Field(default=512, ge=64)
    reranker_fp16: bool = True  # half precision on GPU: much faster, same ranking quality
    text_query_prefix: str = ""  # some encoders (e.g. bge-*-en-v1.5) expect an instruction
    batch_size: int = Field(default=32, ge=1)
    visual_batch_size: int = Field(default=4, ge=1)  # images are memory-heavy on a T4
    visual_max_tokens: int = Field(default=768, ge=64)  # caps patches per image
    device: str = "auto"  # "auto", "cpu" or "cuda"


class RetrievalConfig(StrictModel):
    retrievers: list[str] = Field(default_factory=lambda: ["bm25", "dense"])
    top_k: int = Field(default=10, ge=1)
    candidates_per_retriever: int = Field(default=50, ge=1)
    rrf_k: int = Field(default=60, ge=1)  # constant in reciprocal rank fusion
    use_reranker: bool = False
    visual_slots: int = Field(default=0, ge=0)  # extra ColQwen images added as candidates
    rerank_top_n: int = Field(default=30, ge=1)


class GraphConfig(StrictModel):
    """Settings for evidence-link expansion (the proposed method).

    For each seed u (a top-ranked result) and each linked element v:

        score(v) = max over seeds u of  alpha_r * proximity(u, v) / rank(u)

    alpha_r is the weight of the link type, proximity is 1 for elements within
    ``near_window`` blocks and ``far_factor`` otherwise, and rank(u) is the
    seed's rank within its own source. Elements scoring at least
    ``min_score`` are added, best first, up to ``max_expansion`` of them.
    The reranker then judges the enlarged candidate list.
    """

    enabled: bool = False  # the proposed method switches this on
    edge_types: list[EdgeType] = Field(
        default_factory=lambda: [EdgeType.SAME_PAGE, EdgeType.ADJACENT_PAGE, EdgeType.CAPTION_OF]
    )
    edge_weights: dict[EdgeType, float] = Field(
        default_factory=lambda: {
            EdgeType.SAME_PAGE: 1.0,
            EdgeType.ADJACENT_PAGE: 0.5,
            EdgeType.CAPTION_OF: 1.0,
        }
    )
    near_window: int = Field(default=2, ge=0)
    far_factor: float = Field(default=0.5, ge=0.0, le=1.0)
    num_seeds: int = Field(default=5, ge=1)
    min_score: float = Field(default=0.1, ge=0.0)  # tau: the confidence gate
    max_expansion: int = Field(default=15, ge=0)


class GenerationConfig(StrictModel):
    backend: str = "api"  # "api" or "local", decided in step 5
    max_context_tokens: int = Field(default=6000, ge=500)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class AppConfig(StrictModel):
    experiment_name: str = "default"
    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)


class Secrets(BaseModel):
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    hf_token: str | None = None


def load_config(
    experiment: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load the default config, then layer an experiment file and overrides on top.

    ``experiment`` can be a path or a bare name such as "b4_hybrid", which is
    looked up in ``configs/experiments/``.
    """
    settings = _read_yaml(DEFAULT_CONFIG_PATH)

    if experiment is not None:
        settings = _deep_merge(settings, _read_yaml(_experiment_path(experiment)))
    if overrides:
        settings = _deep_merge(settings, overrides)

    config = AppConfig.model_validate(settings)
    config.paths = config.paths.anchored_at(PROJECT_ROOT)
    return config


def load_secrets() -> Secrets:
    """Read secrets from the environment, loading a local .env file if one exists."""
    load_dotenv(PROJECT_ROOT / ".env")
    values = {name: os.getenv(name.upper()) or None for name in Secrets.model_fields}
    return Secrets(**values)


def _experiment_path(experiment: str | Path) -> Path:
    path = Path(experiment)
    if path.suffix in {".yaml", ".yml"}:
        return path
    return CONFIG_DIR / "experiments" / f"{experiment}.yaml"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Merge nested dictionaries; values in ``update`` win."""
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_overrides(assignments: list[str]) -> dict[str, Any]:
    """Turn ["graph.num_seeds=3", "retrieval.visual_slots=10"] into a nested dict.

    Values are read as YAML, so numbers, booleans and lists work:
    "graph.edge_types=[same_page]".
    """
    overrides: dict[str, Any] = {}
    for assignment in assignments:
        if "=" not in assignment:
            raise ValueError(f"Override must look like key=value, got '{assignment}'")
        dotted_key, raw_value = assignment.split("=", 1)
        *parents, leaf = dotted_key.strip().split(".")
        target = overrides
        for parent in parents:
            target = target.setdefault(parent, {})
        target[leaf] = yaml.safe_load(raw_value)
    return overrides
