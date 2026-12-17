"""Synthetic pilot source and archive checks. No local BrainWeb data are used."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mri_denoising import brainweb, pilot_inputs
from mri_denoising.regions import build_regions
from mri_denoising.volumes import EXPECTED_AFFINE, Volume

DIMS = ("zspace", "yspace", "xspace")


@pytest.fixture
def collection(tmp_path, monkeypatch):
    settings = SimpleNamespace(
        raw_data=tmp_path / "data/raw", processed_data=tmp_path / "data/processed"
    )
    for module in (brainweb, pilot_inputs):
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(module, "load_config", lambda: settings)

    folder = settings.raw_data / "brainweb"
    folder.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    archive = settings.processed_data / "regions/regions.npz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"test archive")
    hashes, records = {}, {}
    for noise in (0, 1, 3, 5, 7, 9, None):
        name = brainweb.filename(noise)
        path = folder / name
        path.write_bytes(name.encode())
        hashes[name] = brainweb.sha256(path)
        records[name] = {
            "noise_percent": noise,
            "local_filename": path.relative_to(tmp_path).as_posix(),
            "original_filename": name,
            "local_sha256": hashes[name],
        }
    (tmp_path / "configs/brainweb_sha256.json").write_text(json.dumps(hashes))
    (folder / "manifest.json").write_text(json.dumps(records))
    return folder, records


@pytest.mark.parametrize("noise", [0, 1, 3, 5, 7, 9, None])
def test_each_local_source_must_match_the_baseline(collection, noise):
    folder, _ = collection
    sources = pilot_inputs.verify_sources()
    assert len(sources) == 10
    assert "data/processed/regions/regions.npz" in sources
    assert "data/raw/brainweb/manifest.json" in sources
    path = folder / brainweb.filename(noise)
    path.write_bytes((folder / brainweb.filename(5 if noise == 0 else 0)).read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        pilot_inputs.verify_sources()


@pytest.mark.parametrize(
    "role,noise,wrong_noise",
    [("reference", 0, 5), ("noisy", 5, 1), ("labels", None, 0)],
)
def test_incorrect_role_rejected_before_decoding(collection, role, noise, wrong_noise):
    folder, records = collection
    records[brainweb.filename(noise)] = records[brainweb.filename(wrong_noise)]
    with pytest.raises(ValueError, match="source assignment"):
        pilot_inputs._load_role(role, folder, records, pilot_inputs.verify_sources())


def test_failed_offline_manifest_verification_stops_preflight(collection, monkeypatch):
    def fail(stage):
        assert stage == "verify"
        raise ValueError("Manifest mismatch")

    monkeypatch.setattr(brainweb, "run", fail)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        pilot_inputs.load_inputs()


@pytest.mark.parametrize(
    "data,dims",
    [
        (np.ones((2, 3, 4), dtype=np.float32), DIMS),
        (np.full((2, 3, 4), np.inf), DIMS),
        (np.ones((2, 3, 4)), DIMS[::-1]),
    ],
)
def test_invalid_decoded_mri(collection, monkeypatch, data, dims):
    folder, records = collection
    volume = Volume(data, EXPECTED_AFFINE.copy(), dims, "int16", {})
    monkeypatch.setattr(brainweb, "validate_file", lambda *args: volume)
    with pytest.raises(ValueError, match="float64|dimension order"):
        pilot_inputs._load_role(
            "reference", folder, records, pilot_inputs.verify_sources()
        )


@pytest.fixture
def anatomy():
    labels = np.array([[[3, 2, 3], [0, 2, 0]], [[3, 0, 2], [0, 2, 3]]], dtype=np.uint8)
    model = Volume(labels, EXPECTED_AFFINE.copy(), DIMS, "uint8", {})
    regions = build_regions(labels)
    arrays = dict(
        **regions.masks(),
        pairs=regions.pairs,
        affine=model.affine.copy(),
        dimensions=np.array(DIMS),
    )
    return model, arrays


def test_archive_matches_labels_and_is_read_only(tmp_path, anatomy):
    model, arrays = anatomy
    path = tmp_path / "regions.npz"
    np.savez_compressed(path, **arrays)
    regions = pilot_inputs._load_archive(path, model)
    for key, array in (regions.masks() | {"pairs": regions.pairs}).items():
        np.testing.assert_array_equal(array, arrays[key], strict=True)
        assert not array.flags.writeable


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "extra",
        "affine",
        "dimensions",
        "integer_mask",
        "wrong_mask",
        "reverse_order",
        "float_pairs",
        "pickle",
    ],
)
def test_reject_and_preserve_inconsistent_archives(tmp_path, anatomy, problem):
    model, arrays = anatomy
    if problem == "missing":
        del arrays["wm_boundary"]
    elif problem == "extra":
        arrays["unknown"] = np.ones(1)
    elif problem == "affine":
        arrays["affine"][0, 3] += 1
    elif problem == "dimensions":
        arrays["dimensions"] = np.array(DIMS[::-1])
    elif problem == "integer_mask":
        arrays["combined"] = arrays["combined"].astype(np.uint8)
    elif problem == "wrong_mask":
        arrays["boundary"][0, 0, 0] = False
    elif problem == "reverse_order":
        # The set still matches, but the archived ordering must also be exact.
        arrays["pairs"] = arrays["pairs"][::-1]
    elif problem == "float_pairs":
        arrays["pairs"] = arrays["pairs"].astype(float)
    elif problem == "pickle":
        arrays["dimensions"] = np.array(DIMS, dtype=object)
    path = tmp_path / "regions.npz"
    np.savez_compressed(path, **arrays)
    original = path.read_bytes()
    with pytest.raises(ValueError):
        pilot_inputs._load_archive(path, model)
    assert path.read_bytes() == original


def test_reject_unapproved_anatomical_totals(anatomy):
    model, _ = anatomy
    summary, _ = pilot_inputs.region_counts(build_regions(model.data), model.affine)
    with pytest.raises(ValueError, match="totals"):
        pilot_inputs._check_totals(summary)


def test_only_the_three_assigned_roles_reach_the_caller(collection, monkeypatch):
    folder, records = collection
    labels = np.tile(np.array([[[2, 3]]], dtype=np.uint8), (181, 1, 1))
    rebuilt = build_regions(labels)
    archive = pilot_inputs.load_config().processed_data / "regions/regions.npz"
    np.savez_compressed(
        archive,
        **rebuilt.masks(),
        pairs=rebuilt.pairs,
        affine=EXPECTED_AFFINE,
        dimensions=np.array(DIMS),
    )

    def decode(path, noise, digest):
        assert path == folder / brainweb.filename(noise)
        assert brainweb.sha256(path) == digest
        assert noise in (0, 5, None)
        data = labels if noise is None else np.full(labels.shape, float(noise))
        return Volume(
            data,
            EXPECTED_AFFINE.copy(),
            DIMS,
            "uint8" if noise is None else "int16",
            {},
        )

    monkeypatch.setattr(brainweb, "run", lambda stage: records)
    monkeypatch.setattr(brainweb, "validate_file", decode)
    # Keep the real depth and affine for slice positions. The tiny synthetic
    # planes deliberately contain far fewer voxels than the approved phantom.
    monkeypatch.setattr(pilot_inputs, "_check_totals", lambda summary: None)
    inputs = pilot_inputs.load_inputs()
    assert np.all(inputs.reference == 0) and np.all(inputs.noisy == 5)
    assert inputs.labels is labels
    assert all(
        not array.flags.writeable
        for array in (inputs.reference, inputs.noisy, inputs.labels)
    )
    assert inputs.evidence["inspection_indices"] == [62, 92, 122]
    assert inputs.evidence["source_sha256"] == pilot_inputs.verify_sources()
    json.dumps(inputs.evidence, allow_nan=False)
