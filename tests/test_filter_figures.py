"""Check that synthetic verification can render without any dataset input."""

from mri_denoising.filter_figures import make_figures


def test_synthetic_figures(tmp_path):
    output = tmp_path / "filters"
    make_figures(output)
    assert sorted(path.name for path in output.iterdir()) == [
        "01_gaussian.png",
        "02_median.png",
        "03_step.png",
        "04_nlm.png",
        "05_axial.png",
    ]
    for path in output.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
