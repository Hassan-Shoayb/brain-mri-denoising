"""Read only the filter specifications from the versioned protocol."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from .config import PROJECT_ROOT

EXPERIMENT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
_CODES = {
    "unfiltered": ("U",),
    "gaussian": ("G1", "G2"),
    "median": ("M1", "M2"),
    "nlm": ("N1", "N2"),
}


@dataclass(frozen=True)
class FilterSpec:
    """A named operation and its 2D library keywords, without evaluation data."""

    method: str
    parameters: dict


class _UniqueLoader(yaml.SafeLoader):
    """Prevent a second YAML key from silently overriding a setting."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return result


def _require_fields(mapping, names, label):
    if not isinstance(mapping, dict) or set(mapping) != set(names):
        raise ValueError(f"Expected {label} fields {tuple(names)}")


def _fixed(method, entry):
    """Check protocol invariants. Pass only the YAML values to the libraries."""
    if method == "unfiltered":
        _require_fields(entry, ("operation", "variants"), method)
        if entry["operation"] != "identity":
            raise ValueError("U must be the unchanged control")
        return {}

    fields = ["api", "fixed", "variants"]
    if method == "nlm":
        fields.append("internal_padding")
    _require_fields(entry, fields, method)
    if method == "gaussian":
        api = "scipy.ndimage.gaussian_filter"
        expected = {"order": 0, "mode": "reflect", "truncate": 4.0}
    elif method == "median":
        api = "scipy.ndimage.median_filter"
        expected = {"origin": 0, "mode": "reflect"}
    else:
        api = "skimage.restoration.denoise_nl_means"
        if entry["internal_padding"] != "numpy_reflect":
            raise ValueError("Expected internal NumPy reflection")
        expected = {
            "patch_size": 5,
            "patch_distance": 6,
            "fast_mode": True,
            "sigma": 0,
            "preserve_range": True,
            "channel_axis": None,
        }
    fixed = entry["fixed"]
    _require_fields(fixed, expected, method)
    # YAML booleans must not pass as integer settings or vice versa.
    if entry["api"] != api or any(
        type(fixed[k]) is not type(v) or fixed[k] != v for k, v in expected.items()
    ):
        raise ValueError(f"Unexpected {method} API or fixed parameters")
    return fixed


def _strength(method, variant):
    """Validate the method-specific strength and return its scalar magnitude."""
    if method == "unfiltered":
        _require_fields(variant, (), "control")
        return 0
    if method == "median":
        _require_fields(variant, ("size",), method)
        size = variant["size"]
        if (
            not isinstance(size, list)
            or len(size) != 2
            or not all(type(n) is int for n in size)
            or size[0] != size[1]
            or size[0] < 3
            or size[0] % 2 == 0
        ):
            raise ValueError("Median size must be an odd square of side at least 3")
        return size[0]

    key = "sigma" if method == "gaussian" else "h"
    _require_fields(variant, (key,), method)
    value = variant[key]
    if type(value) not in (int, float) or value <= 0 or not isfinite(value):
        raise ValueError(f"Expected finite positive {key}")
    return value


def load_filters(path: Path = EXPERIMENT_CONFIG) -> dict[str, FilterSpec]:
    """Validate the seven variants without exposing paths, masks or metrics."""
    try:
        design = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid experiment YAML") from exc
    if not isinstance(design, dict):
        raise ValueError("Expected a YAML mapping")
    methods = design.get("methods")
    _require_fields(methods, _CODES, "method")
    filters = {}
    for method, codes in _CODES.items():
        entry = methods[method]
        fixed = _fixed(method, entry)
        variants = entry["variants"]
        _require_fields(variants, codes, method)
        previous = -1
        for code in codes:
            variant = variants[code]
            strength = _strength(method, variant)
            if strength <= previous:
                raise ValueError(f"Expected increasing strengths for {method}")
            previous = strength
            filters[code] = FilterSpec(method, fixed | variant)
    return filters
