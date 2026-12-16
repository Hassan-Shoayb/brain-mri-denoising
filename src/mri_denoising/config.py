"""Load the checkout's settings without reading data or creating directories."""

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class Settings:
    """Validated settings for one checkout."""

    raw_data: Path
    processed_data: Path
    results: Path
    random_seed: int
    log_level: str
    log_format: str


def _project_path(value: str) -> Path:
    """Keep configured directories inside this checkout."""
    path = Path(value)
    resolved = (PROJECT_ROOT / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Expected a project-relative path, got {value!r}")
    return resolved


def load_config(path: Path = DEFAULT_CONFIG) -> Settings:
    """Read YAML settings. All data and output paths use the repository root."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    paths = config["paths"]
    seed = config["random_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("random_seed must be a non-negative integer")

    level = config["logging"]["level"]
    if level not in logging.getLevelNamesMapping():
        raise ValueError(f"Unknown logging level {level!r}")

    return Settings(
        raw_data=_project_path(paths["raw_data"]),
        processed_data=_project_path(paths["processed_data"]),
        results=_project_path(paths["results"]),
        random_seed=seed,
        log_level=level,
        log_format=config["logging"]["format"],
    )


def configure_logging(settings: Settings) -> None:
    """Set up console logging at application startup, respecting existing handlers."""
    logging.basicConfig(level=settings.log_level, format=settings.log_format)
