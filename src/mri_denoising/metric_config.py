"""Read the numerical settings and identifier matrix for protocol revision 2."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from .filter_config import EXPERIMENT_CONFIG, _UniqueLoader


@dataclass(frozen=True)
class MetricConfig:
    ssim_kwargs: dict
    perimeter: int
    atol: float
    rtol: float
    matrix: dict[int, dict[str, str]]


def load_metric_config(path: Path = EXPERIMENT_CONFIG) -> MetricConfig:
    """Reject drift in the numerical conventions before measuring or pairing."""
    try:
        design = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader)
        evaluation = design["evaluation"]
        ssim = evaluation["ssim"]
        kwargs = ssim["kwargs"].copy()
        perimeter = ssim["exclude_perimeter_pixels"]
        regions = design["regions"]
        if (
            regions["gm_label"] != 2
            or regions["wm_label"] != 3
            or regions["connectivity"] != "axial_four"
            or regions["pair_order"] != ["gm", "wm"]
            or design["processing"]["axial_axis"] != 0
        ):
            raise ValueError("Inconsistent anatomical region specification")
        if (
            evaluation["retain_per_slice"] is not True
            or evaluation["empty_region"] != "NA"
            or evaluation["psnr"]
            != {"mse": "pooled_unique_voxels", "zero_mse_db": "+inf"}
            or evaluation["contrast"]
            != {
                "unit_of_analysis": "unique_pair",
                "direction": "wm_minus_gm",
                "difference": "evaluated_minus_reference",
                "boundary_contrast_error": "mean_absolute_difference",
                "signed_boundary_contrast_bias": "mean_signed_difference",
            }
            or any(
                evaluation[f"{name}_mae"]
                != {"region": name, "unit_of_analysis": "unique_voxel"}
                for name in ("boundary", "non_interface")
            )
        ):
            raise ValueError("Inconsistent revision 2 metric definitions")
        comparison = design["comparison"]
        tie = comparison["tie"]
        matrix = design["matrix"]
        noise = design["dataset"]["input_noise_percent"]
        expected_cells = design["expected_cells"]
        if (
            design["protocol"]["revision"] != 2
            or evaluation["primary"] != "combined"
            or evaluation["secondary"] != "whole_volume"
            or evaluation["data_range"] != "full_decoded_reference_max_minus_min"
            or evaluation["pooling"] != "all_eligible_elements_per_cell"
            or comparison["control"] != "U"
            or comparison["delta"] != "filtered_minus_same_noise_control"
            or tie != {"atol": 1e-12, "rtol": 1e-12, "rule": "max_absolute_or_relative"}
        ):
            raise ValueError("Inconsistent revision 2 measurement or comparison rules")
        if (
            ssim["api"] != "skimage.metrics.structural_similarity"
            or ssim["input"] != "complete_axial_slices"
            or ssim["pool"] != "valid_centres_in_region"
            or ssim["effective_window"] != [11, 11]
            or type(perimeter) is not int
            or perimeter != 5
            or kwargs
            != {
                "gaussian_weights": True,
                "sigma": 1.5,
                "win_size": None,
                "use_sample_covariance": False,
                "K1": 0.01,
                "K2": 0.03,
                "data_range": "L",
                "full": True,
                "channel_axis": None,
            }
            or kwargs["gaussian_weights"] is not True
            or kwargs["full"] is not True
            or kwargs["use_sample_covariance"] is not False
        ):
            raise ValueError("Inconsistent revision 2 SSIM settings")
    except (yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed metric configuration") from exc

    codes = ("U", "G1", "G2", "M1", "M2", "N1", "N2")
    expected = {
        n: {code: f"n{n:02d}-{code}" for code in codes} for n in (1, 3, 5, 7, 9)
    }
    if (
        matrix != expected
        or any(type(n) is not int for n in matrix)
        or noise != list(expected)
        or expected_cells != {"control": 5, "filtered": 30, "total": 35}
    ):
        raise ValueError("Expected the 35 unique revision 2 evaluation IDs")
    del kwargs["data_range"]  # Replaced with the reference-derived L at evaluation.
    return MetricConfig(kwargs, perimeter, tie["atol"], tie["rtol"], matrix)
