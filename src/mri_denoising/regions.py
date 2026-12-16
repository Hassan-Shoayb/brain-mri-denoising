"""Boolean tissue regions and direct grey–white contacts in native axial planes."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np

from .volumes import TISSUES

GM, WM = 2, 3
MASK_NAMES = (
    "gm",
    "wm",
    "combined",
    "boundary",
    "gm_boundary",
    "wm_boundary",
    "non_interface",
)


@dataclass(frozen=True)
class Regions:
    """Seven native-grid masks and an (N, 2, 3) array of GM-first index pairs."""

    gm: np.ndarray
    wm: np.ndarray
    combined: np.ndarray
    boundary: np.ndarray
    gm_boundary: np.ndarray
    wm_boundary: np.ndarray
    non_interface: np.ndarray
    pairs: np.ndarray

    def masks(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in MASK_NAMES}


def axial_coordinates(affine: np.ndarray, n_slices: int) -> np.ndarray:
    """Return the world z coordinate of each native plane, after checking axis 0."""
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Invalid affine")
    if nib.aff2axcodes(affine) != ("S", "A", "R") or not np.allclose(
        affine[2, 1:3], 0, rtol=0, atol=1e-8
    ):
        raise ValueError("Expected axial planes in native SAR orientation")
    return affine[2, 3] + affine[2, 0] * np.arange(n_slices)


def axial_index(affine: np.ndarray, z_mm: float, n_slices: int) -> int:
    """Locate an exact physical slice centre without interpolation."""
    coordinates = axial_coordinates(affine, n_slices)
    matches = np.flatnonzero(np.isclose(coordinates, z_mm, rtol=0, atol=1e-6))
    if matches.size != 1:
        raise ValueError(f"No unique axial slice centre at z = {z_mm} mm")
    return int(matches[0])


def _check_labels(labels: np.ndarray) -> None:
    if not isinstance(labels, np.ndarray) or labels.ndim != 3 or not labels.size:
        raise ValueError("Expected a nonempty 3D label array in (z, y, x) order")
    if (
        labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= len(TISSUES)
    ):
        raise ValueError("Expected discrete BrainWeb integer codes 0 through 9")


def build_regions(labels: np.ndarray) -> Regions:
    """Compare right and upper neighbours once per slice. Mark both endpoints."""
    _check_labels(labels)
    gm, wm = labels == GM, labels == WM
    combined = gm | wm
    boundary = np.zeros_like(combined)
    blocks = []
    # Cropped views exclude out-of-plane, diagonal and wrapped neighbours.
    for axis in (2, 1):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        a, b = tuple(first), tuple(second)
        contact = (gm[a] & wm[b]) | (wm[a] & gm[b])
        boundary[a] |= contact
        boundary[b] |= contact

        # Coordinate rows follow native index order within each direction.
        starts = np.argwhere(contact).astype(np.int32)
        ends = starts.copy()
        ends[:, axis] += 1
        pairs = np.stack((starts, ends), axis=1)
        reverse = wm[tuple(starts.T)]
        pairs[reverse] = pairs[reverse, ::-1]
        blocks.append(pairs)

    return Regions(
        gm=gm,
        wm=wm,
        combined=combined,
        boundary=boundary,
        gm_boundary=boundary & gm,
        wm_boundary=boundary & wm,
        non_interface=combined & ~boundary,
        pairs=np.concatenate(blocks),
    )


def _reference_contacts(plane: np.ndarray) -> set[tuple[int, int, int, int]]:
    """Independent check from each grey voxel in all four directions."""
    height, width = plane.shape
    values = plane.tolist()
    expected = set()
    for y, x in np.argwhere(plane == GM).tolist():
        for row, col in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= row < height and 0 <= col < width and values[row][col] == WM:
                expected.add((y, x, row, col))
    return expected


def validate_regions(labels: np.ndarray, regions: Regions) -> None:
    """Cross-check every pair, its endpoints and the complete tissue partition."""
    _check_labels(labels)
    for name, mask in regions.masks().items():
        if mask.shape != labels.shape or mask.dtype != np.bool_:
            raise ValueError(f"Invalid shape or Boolean dtype for {name}")
    gm, wm = regions.gm, regions.wm
    if not np.array_equal(gm, labels == GM) or not np.array_equal(wm, labels == WM):
        raise ValueError("Tissue masks differ from the original labels")
    if (gm & wm).any() or not np.array_equal(gm | wm, regions.combined):
        raise ValueError("Invalid GM and WM union")

    pairs = regions.pairs
    if pairs.ndim != 3 or pairs.shape[1:] != (2, 3) or pairs.dtype.kind not in "iu":
        raise ValueError("Expected integer pairs with shape (N, 2, 3)")
    if np.any(pairs < 0) or np.any(pairs >= labels.shape):
        raise ValueError("Boundary pair outside the volume")
    if np.any(pairs[:, 0, 0] != pairs[:, 1, 0]):
        raise ValueError("Boundary pair crosses axial slices")
    for z, plane in enumerate(labels):
        rows = pairs[pairs[:, 0, 0] == z, :, 1:].reshape(-1, 4)
        observed = {tuple(row) for row in rows.tolist()}
        if len(observed) != len(rows):
            raise ValueError(f"Duplicate pair on slice {z}")
        if observed != _reference_contacts(plane):
            raise ValueError(f"Missing or invalid pair on slice {z}")

    endpoints = np.zeros_like(gm)
    endpoints[tuple(pairs.reshape(-1, 3).T)] = True
    if not np.array_equal(endpoints, regions.boundary):
        raise ValueError("Boundary must equal the set of all pair endpoints")
    if not np.array_equal(regions.gm_boundary, endpoints & gm) or not np.array_equal(
        regions.wm_boundary, endpoints & wm
    ):
        raise ValueError("Incorrect boundary sides")
    other = regions.non_interface
    if (endpoints & other).any() or not np.array_equal(
        endpoints | other, regions.combined
    ):
        raise ValueError("Boundary and non-interface tissue must partition GM and WM")
