"""Check protocol selection without any MRI files or experimental execution."""

import pytest
import yaml

from mri_denoising.filter_config import EXPERIMENT_CONFIG, load_filters


def test_approved_variants_and_matrix(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = load_filters()
    assert tuple(settings) == ("U", "G1", "G2", "M1", "M2", "N1", "N2")
    assert settings["U"].parameters == {}
    assert [settings[c].parameters["sigma"] for c in ("G1", "G2")] == [0.5, 1.0]
    assert [settings[c].parameters["size"] for c in ("M1", "M2")] == [[3, 3], [5, 5]]
    assert [settings[c].parameters["h"] for c in ("N1", "N2")] == [20, 40]
    design = yaml.safe_load(EXPERIMENT_CONFIG.read_text())
    assert design["protocol"]["revision"] == 2
    assert design["protocol"]["execution_authorised"] is False
    assert design["matrix"] == {
        noise: {code: f"n{noise:02d}-{code}" for code in settings}
        for noise in [1, 3, 5, 7, 9]
    }


@pytest.mark.parametrize(
    "field,bad",
    [
        ("other", {}),
        ("unfiltered.operation", "filter"),
        ("unfiltered.variants.U", {"sigma": 0}),
        ("gaussian.api", "unsupported.gaussian_filter"),
        ("gaussian.fixed.order", False),
        ("gaussian.fixed.mode", "wrap"),
        ("gaussian.fixed.truncate", -1),
        ("gaussian.variants.G1.sigma", 0),
        ("gaussian.variants.G1.sigma", 1.1),
        ("gaussian.variants.G2.sigma", float("inf")),
        ("gaussian.variants.G2.radius", 1),
        ("median.variants.M1.size", [3, 5]),
        ("median.variants.M1.size", [2, 2]),
        ("median.variants.M1.size", [3.0, 3]),
        ("median.variants.M1.size", 3),
        ("median.fixed.origin", 1),
        ("median.variants.M2", None),
        ("nlm.internal_padding", "wrap"),
        ("nlm.fixed.patch_size", 4),
        ("nlm.fixed.patch_distance", -1),
        ("nlm.fixed.fast_mode", 1),
        ("nlm.fixed.sigma", 0.5),
        ("nlm.fixed.channel_axis", 0),
        ("nlm.fixed.preserve_range", False),
        ("nlm.variants.N1.h", True),
        ("nlm.variants.N1.h", -1),
        ("nlm.variants.N1.h", float("nan")),
        ("nlm.variants.N2.h", "40"),
        ("nlm.variants.N3", {"h": 60}),
        ("nlm.variants.N1", {}),
    ],
)
def test_reject_invalid_settings(tmp_path, field, bad):
    methods = yaml.safe_load(EXPERIMENT_CONFIG.read_text())["methods"]
    *parents, key = field.split(".")
    target = methods
    for name in parents:
        target = target[name]
    target[key] = bad
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump({"methods": methods}))
    with pytest.raises(ValueError):
        load_filters(path)


@pytest.mark.parametrize(
    "text", ["", "[]", "methods: [", "{}", "methods: null", "methods: A\nmethods: B"]
)
def test_invalid_yaml_or_missing_methods(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_filters(path)


def test_duplicate_key_even_if_last_value_is_correct(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(EXPERIMENT_CONFIG.read_text().replace("h: 20}", "h: 0, h: 20}"))
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_filters(path)
