"""Check configuration, path resolution and repeatable numerical setup."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from mri_denoising import configure_logging, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_paths_are_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = load_config()
    assert settings.raw_data == ROOT / "data" / "raw"
    assert settings.processed_data == ROOT / "data" / "processed"
    assert settings.results == ROOT / "results"
    for directory in (settings.raw_data, settings.processed_data, settings.results):
        assert directory.is_dir()


def test_configured_seed_is_repeatable():
    seed = load_config().random_seed
    assert seed == 42
    first = np.random.default_rng(seed).random((2, 3))
    second = np.random.default_rng(seed).random((2, 3))
    np.testing.assert_array_equal(first, second)


def test_console_logging_settings():
    settings = load_config()
    assert settings.log_level == "INFO"
    with patch("logging.basicConfig") as setup:
        configure_logging(settings)
    setup.assert_called_once_with(level="INFO", format=settings.log_format)


@pytest.mark.parametrize("value", ["../outside", "/absolute/path"])
def test_rejects_non_project_paths(tmp_path, value):
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    config["paths"]["raw_data"] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="project-relative"):
        load_config(path)
