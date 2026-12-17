"""Small synthetic probes for the pinned fast NLM implementation."""

import numpy as np

from .filter_config import load_filters
from .filters import filter_slice

_DIRECTIONS = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}
CASES = (*_DIRECTIONS, "10h", "12h")


def probe_image(code: str, case: str) -> np.ndarray:
    """Construct a fresh 41 × 41 fixture. The readout is always at (20, 20)."""
    if code not in ("N1", "N2") or case not in CASES:
        raise ValueError("Expected an NLM code and a named synthetic probe")
    h = load_filters()[code].parameters["h"]
    image = np.zeros((41, 41), dtype=np.float64)
    if case in _DIRECTIONS:
        dr, dc = _DIRECTIONS[case]
        image[20 + 6 * dr, 20 + 6 * dc] = h
        image[20 + 8 * dr, 20 + 8 * dc] = 12 * h
    else:
        image[20, 26] = (10 if case == "10h" else 12) * h
    return image


def main() -> None:
    """Print only synthetic centre intensities. No files or timings."""
    print("Synthetic fast NLM verification at (20, 20)")
    for code in ("N1", "N2"):
        for case in CASES:
            result = filter_slice(probe_image(code, case), code)
            print(f"{code} {case:>5}  {result[20, 20]:.17g}")


if __name__ == "__main__":
    main()
