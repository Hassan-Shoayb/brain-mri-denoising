"""Opt-in data check. Run explicitly with pytest tests/verify_brainweb.py."""

from mri_denoising.brainweb import filename, run
from mri_denoising.volumes import PUBLISHED_COUNTS


def test_local_collection():
    records = run("verify")
    assert len(records) == 7
    for record in records.values():
        assert record["dimensions"] == [181, 217, 181]
        assert record["voxel_spacing_mm"] == [1, 1, 1]
        assert record["orientation"] == ["S", "A", "R"]
        assert record["nonfinite_voxels"] == 0
    tissues = records[filename(None)]["tissues"]
    assert tuple(row["voxels"] for row in tissues) == PUBLISHED_COUNTS
    assert sum(row["volume_mm3"] for row in tissues) == 7109137
