"""Quick installation check using only a small array in memory."""

from importlib import import_module

import numpy as np
from scipy.linalg import norm

import mri_denoising


def test_scientific_environment():
    for name in ("matplotlib", "pandas", "skimage", "nibabel", "yaml"):
        import_module(name)

    settings = mri_denoising.load_config()
    assert settings.results.is_dir()
    values = np.arange(6, dtype=float).reshape(2, 3)
    np.testing.assert_allclose(norm(values, axis=1), np.sqrt([5, 50]))
