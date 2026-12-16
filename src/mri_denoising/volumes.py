"""Read BrainWeb MINC 1 data in native axis order and check physical geometry."""

import gzip
import io
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.minc1 import Minc1File
from scipy.io import netcdf_file

TISSUES = (
    "Background",
    "Cerebrospinal fluid",
    "Grey matter",
    "White matter",
    "Fat",
    "Muscle/Skin",
    "Skin",
    "Skull",
    "Glial matter",
    "Connective tissue",
)
# BrainWeb's discrete-model volumes in mm³, one voxel per mm³ on this grid.
PUBLISHED_COUNTS = (
    3001960,
    371945,
    902912,
    674777,
    146514,
    617482,
    726649,
    362561,
    5987,
    298350,
)
# Columns map the published native (z, y, x) indices to world (x, y, z) mm.
EXPECTED_AFFINE = np.array(
    [
        [0, 0, 1, -90],
        [0, 1, 0, -126],
        [1, 0, 0, -72],
        [0, 0, 0, 1],
    ],
    dtype=float,
)
EXPECTED_SHAPE = (181, 217, 181)
MAX_BYTES = 20_000_000  # Both the gzip stream and decoded MINC are below this.


@dataclass
class Volume:
    """The file-defined values and the voxel-to-world transform, without resampling."""

    data: np.ndarray
    affine: np.ndarray
    dimensions: tuple[str, ...]
    stored_dtype: str
    scaling: dict

    def describe(self) -> dict:
        spacing = nib.affines.voxel_sizes(self.affine)
        return {
            "dimensions": list(self.data.shape),
            "axis_names": list(self.dimensions),
            "orientation": list(nib.aff2axcodes(self.affine)),
            "affine_mm": self.affine.tolist(),
            "origin_xyz_mm": self.affine[:3, 3].tolist(),
            "voxel_spacing_mm": spacing.tolist(),
            "field_of_view_mm": (spacing * self.data.shape).tolist(),
            "stored_dtype": self.stored_dtype,
            "loaded_dtype": str(self.data.dtype),
            "scaling": self.scaling,
            "intensity_range": [float(self.data.min()), float(self.data.max())],
            "mean": float(self.data.mean()),
            "std": float(self.data.std()),
            "nonfinite_voxels": int(np.count_nonzero(~np.isfinite(self.data))),
        }


def validate_grid(shape, affine, reference_shape, reference_affine):
    """Require identical voxel correspondence, including direction and world origin."""
    if len(shape) != 3 or tuple(shape) != tuple(reference_shape):
        raise ValueError(f"Incompatible 3D shape: {shape} vs {reference_shape}")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Invalid spatial affine")
    if nib.aff2axcodes(affine) != nib.aff2axcodes(reference_affine):
        raise ValueError("Incompatible anatomical orientation")
    if not np.allclose(affine, reference_affine, atol=1e-6, rtol=0):
        raise ValueError("Incompatible physical grid (affine, spacing or origin)")


def tissue_counts(labels: np.ndarray) -> np.ndarray:
    """Count exact categories. Never round or threshold a floating-point map."""
    if labels.ndim != 3 or labels.dtype.kind not in "iu":
        raise ValueError("Expected discrete 3D integer tissue labels")
    if labels.min() < 0 or labels.max() >= len(TISSUES):
        raise ValueError("Unexpected tissue code")
    counts = np.bincount(labels.ravel(), minlength=len(TISSUES))
    if not counts[2] or not counts[3]:
        raise ValueError("Grey matter or white matter is missing")
    return counts


def check_anatomy(volume: Volume) -> list[dict]:
    counts = tissue_counts(volume.data)
    if not np.array_equal(counts, PUBLISHED_COUNTS):
        raise ValueError(f"Counts differ from BrainWeb's table: {counts.tolist()}")
    voxel_mm3 = abs(float(np.linalg.det(volume.affine[:3, :3])))
    return [
        {
            "label": i,
            "tissue": name,
            "voxels": int(n),
            "volume_mm3": float(n * voxel_mm3),
        }
        for i, (name, n) in enumerate(zip(TISSUES, counts, strict=True))
    ]


def load_minc(path: Path, *, labels: bool = False) -> Volume:
    """Read a gzip MINC 1 file, validating its archive, storage and scaling."""
    # Reading through EOF checks the gzip CRC. Bound the expansion before parsing.
    with gzip.open(path, "rb") as stream:
        payload = stream.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES or not payload.startswith(b"CDF\x01"):
        raise ValueError("Expected a BrainWeb MINC 1 (classic NetCDF) volume")
    with netcdf_file(io.BytesIO(payload), mmap=False) as source:
        variables = source.variables
        image = variables["image"]
        dims = image.dimensions
        if len(dims) != 3 or set(dims) != {"xspace", "yspace", "zspace"}:
            raise ValueError("Expected three spatial MINC dimensions")
        for name in dims:
            axis = variables[name]
            if axis.units != b"mm" or not np.isfinite([axis.start, axis.step]).all():
                raise ValueError(f"Invalid spatial axis {name}")
            if axis.step == 0 or axis.alignment != b"centre":
                raise ValueError(f"Invalid step or alignment on {name}")
        if image.complete != b"true_":
            raise ValueError("Partial MINC image")
        minc = Minc1File(source)
        affine = minc.get_affine()
        dtype = minc.get_data_dtype()
        raw = image.data.view(dtype)
        valid = np.asarray(image.valid_range, dtype=float)
        expected = [0, 9] if labels else [0, 4095]
        if dtype.name != ("uint8" if labels else "int16") or not np.array_equal(
            valid, expected
        ):
            raise ValueError("Unexpected stored data type or MINC valid range")
        if raw.min() < valid[0] or raw.max() > valid[1]:
            raise ValueError("Invalid stored intensity outside MINC valid range")
        lo, hi = variables["image-min"], variables["image-max"]
        expected_dims = () if labels else (dims[0],)
        if lo.dimensions != expected_dims or hi.dimensions != expected_dims:
            raise ValueError("Unexpected MINC scaling dimensions")
        if not np.isfinite([lo.data, hi.data]).all() or np.any(lo.data > hi.data):
            raise ValueError("Invalid MINC intensity scale")

        scaled = minc.get_scaled_data()
        if not np.isfinite(scaled).all():
            raise ValueError("Invalid non-finite intensity")
        if labels:
            if not np.array_equal(raw, scaled):
                raise ValueError("MINC scaling would change discrete tissue codes")
            data = raw.copy()
            tissue_counts(data)
        else:
            # Independently check NiBabel's decoding against every slice's endpoints.
            for i, plane in enumerate(raw):
                low, high = lo.data[i], hi.data[i]
                decoded = low + (plane - valid[0]) / (valid[1] - valid[0]) * (
                    high - low
                )
                if not np.allclose(decoded, scaled[i], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"MINC scaling mismatch on slice {i}")
            data = scaled
        scaling = {
            "stored_valid_range": valid.tolist(),
            "scale_dimensions": list(lo.dimensions),
            "image_min_range": [float(lo.data.min()), float(lo.data.max())],
            "image_max_range": [float(hi.data.min()), float(hi.data.max())],
        }
        return Volume(data, affine, dims, dtype.name, scaling)
