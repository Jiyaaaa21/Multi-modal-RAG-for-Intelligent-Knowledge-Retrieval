"""Small runtime helpers shared by scripts and model loaders."""

from __future__ import annotations

import logging

# Libraries that log every HTTP request or file lookup at INFO level.
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "filelock",
    "huggingface_hub",
    "sentence_transformers",
    "transformers",
)


def configure_logging(level: int = logging.INFO) -> None:
    """Show our own progress messages while hiding third-party request logs."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def resolve_device(device: str = "auto") -> str:
    """Turn "auto" into "cuda" when a GPU is available, otherwise "cpu"."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
