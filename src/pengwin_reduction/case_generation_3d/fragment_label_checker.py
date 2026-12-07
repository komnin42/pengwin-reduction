"""Check that a fragment label volume is a valid split of the bone."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .mask_reader import VOXEL_CONNECTIVITY


def validate_fragment_labels(
    labels: np.ndarray,
    source_mask: np.ndarray,
    expected_fragments: int,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Check coverage, disjoint labels, count, and face connectivity."""

    labels = np.asarray(labels)
    source_mask = np.asarray(source_mask, dtype=bool)
    errors: list[str] = []
    ids = [int(x) for x in np.unique(labels) if x != 0]
    expected_ids = list(range(1, expected_fragments + 1))
    if ids != expected_ids:
        errors.append(f"labels are {ids}, expected {expected_ids}")
    if not np.array_equal(labels > 0, source_mask):
        errors.append("fragment union does not exactly equal the source mask")
    if np.any(labels[~source_mask] != 0):
        errors.append("labels extend outside the source mask")

    fragments: list[dict[str, Any]] = []
    for fragment_id in ids:
        fragment = labels == fragment_id
        _, components = ndi.label(fragment, structure=VOXEL_CONNECTIVITY)
        count = int(fragment.sum())
        fragments.append(
            {
                "fragment_id": str(fragment_id),
                "voxels": count,
                "fraction": float(count / source_mask.sum()),
                "connected_components": int(components),
            }
        )
        if components != 1:
            errors.append(f"fragment {fragment_id} has {components} connected components")

    report = {"valid": not errors, "errors": errors, "fragments": fragments}
    if errors and raise_on_error:
        raise ValueError("Invalid fracture labels: " + "; ".join(errors))
    return report
