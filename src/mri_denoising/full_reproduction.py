"""Read-only integrity and exact reproduction checks for the 5% pilot."""

import hashlib
import json
from pathlib import Path

from .brainweb import sha256
from .config import PROJECT_ROOT
from .pilot import APPROVED, CELLS

PILOT_ID = "pilot-5pct-20261217T124541Z-3e161ff0"
PILOT_COMMIT = "39a503ee1be0944bc406adee614ea648aacea933"
PILOT_FOLDER = PROJECT_ROOT / "results" / "pilot" / PILOT_ID
INVENTORY_SHA256 = "637898c5e227d62b960941a89ec5ee41d96fd51ec24df42d2e9d4a4473e1ba9d"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_pilot() -> dict:
    """Check the locally pinned inventory, then every listed pilot artifact."""
    inventory = PILOT_FOLDER / "checksums.json"
    if (
        inventory.is_symlink()
        or not inventory.is_file()
        or sha256(inventory) != INVENTORY_SHA256
    ):
        raise ValueError("Historical pilot checksum inventory changed")
    files = _read(inventory)["sha256"]
    if len(files) != 17 or (PILOT_FOLDER / "failure.json").exists():
        raise ValueError("Incomplete historical pilot")
    for name, digest in files.items():
        path = PILOT_FOLDER / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Historical pilot artifact missing or changed: {name}")

    manifest = _read(PILOT_FOLDER / "manifest.json")
    preflight = _read(PILOT_FOLDER / "preflight.json")
    config_hash = hashlib.sha256(preflight["config_yaml"].encode()).hexdigest()
    if (
        manifest["status"] != "technical checks passed"
        or tuple(manifest["cell_order"]) != CELLS
        or manifest["run_id"] != PILOT_ID
        or manifest["commit"] != PILOT_COMMIT
        or manifest["sha256"] != APPROVED
        or config_hash != APPROVED["configs/experiment.yaml"]
    ):
        raise ValueError("Unexpected pilot identity, revision or configuration")
    return {
        "run_id": PILOT_ID,
        "commit": PILOT_COMMIT,
        "config_sha256": config_hash,
        "inventory_sha256": INVENTORY_SHA256,
        "verified_files": len(files),
    }


def _pairs(records):
    """Match pairs by both IDs and preserve duplicates for mismatch reporting."""
    rows = {}
    for row in records:
        a, b = row["evaluated"], row["baseline"]
        if a in CELLS or b in CELLS:
            rows.setdefault(f"{a} vs {b}", []).append(row["changes"])
    return rows


def compare_pilot(folder: Path) -> dict:
    """Check fresh 5% results exactly. Pilot records exclude timing."""
    pilot = verify_pilot()
    differences = []
    maximum = 0.0

    def compare(field, old, new):
        # Compare serialized values directly, preserving NA, +inf, -inf and signed zero.
        nonlocal maximum
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(old.keys() | new.keys()):
                compare(
                    f"{field}.{key}",
                    old.get(key, "<missing>"),
                    new.get(key, "<missing>"),
                )
            return
        if isinstance(old, list) and isinstance(new, list):
            compare(f"{field}.length", len(old), len(new))
            for i, (a, b) in enumerate(zip(old, new, strict=False)):
                compare(f"{field}[{i}]", a, b)
            return
        if type(old) is type(new) and old == new:
            if not isinstance(old, float) or old.hex() == new.hex():
                return
        if type(old) in (float, int) and type(new) in (float, int):
            maximum = max(maximum, abs(old - new))
        differences.append({"field": field, "pilot": old, "full": new})

    previous = _read(PILOT_FOLDER / "preflight.json")
    current = _read(folder / "preflight.json")
    for name, old, new in (
        (
            "sources",
            previous["input_checks"]["source_sha256"],
            current["input_checks"]["source_sha256"],
        ),
        ("arrays", previous["array_sha256"], current["array_sha256"]),
    ):
        for key, digest in old.items():
            compare(f"{name}.{key}", digest, new.get(key))

    slices = 0
    for key in CELLS:
        old = _read(PILOT_FOLDER / f"{key}.json")
        new = _read(folder / "cells" / f"{key}.json")
        compare(f"{key}.evaluation_id", key, new["evaluation_id"])
        for field in ("output_float64_sha256", "counts"):
            compare(
                f"{key}.{field}",
                old["verification"][field],
                new["verification"].get(field),
            )
        compare(f"{key}.measurements", old["measurements"], new["measurements"])
        slices += len(new["measurements"]["slices"])

    old = _read(PILOT_FOLDER / "comparisons.json")
    new = _read(folder / "comparisons.json")
    pairs = 0
    for name in ("controls", "strengths"):
        expected = _pairs(old[name])
        compare(name, expected, _pairs(new[name]))
        pairs += len(expected)
    return {
        "pilot": pilot,
        "runtime_excluded": True,
        "cells_checked": len(CELLS),
        "output_hashes_checked": len(CELLS),
        "slices_checked": slices,
        "paired_comparisons_checked": pairs,
        "max_absolute_difference": maximum,
        "differences": differences,
        "passed": not differences,
    }
