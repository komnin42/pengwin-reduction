"""Do fragments already stick into each other in their fractured (start) position?

Real bone pieces cannot be inside each other, so cases where they are get a new
displacement (generator) or are left out (case preparation). Rule from the
proposal: a pair overlaps if at least 3 points are more than 2 mm inside the
other fragment.
"""

import numpy as np

from .penetration_depth_estimator import penetration_depths


def overlapping_pairs(fragments, tolerance_mm, min_points):
    """List the fragment pairs that overlap at the start.

    Parameters
    ----------
    fragments : dict of str to PreparedFragment
        All fragments of a case, in their fractured position.
    tolerance_mm : float
        Depth a point must exceed inside the other fragment to count.
    min_points : int
        Points (both directions together) needed for a pair to overlap.

    Returns
    -------
    list of dict
        ``{"pair": [a, b], "points_inside": n}`` per overlapping pair, pairs in
        ascending id order; empty if no fragments overlap.
    """
    ids = sorted(fragments, key=int)
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            inside = int((penetration_depths(fragments[a].sample_points, fragments[b]) > tolerance_mm).sum()
                         + (penetration_depths(fragments[b].sample_points, fragments[a]) > tolerance_mm).sum())
            if inside >= min_points:
                pairs.append({"pair": [a, b], "points_inside": inside})
    return pairs


def overlapping_points(fragments, tolerance_mm):
    """Mark the sample points that lie inside another fragment, e.g. to draw them.

    Parameters
    ----------
    fragments : dict of str to PreparedFragment
        All fragments of a case, in their fractured position.
    tolerance_mm : float
        Depth a point must exceed inside another fragment to count.

    Returns
    -------
    dict of str to numpy.ndarray
        Fragment id to one flag per sample point, True if it lies deeper than
        ``tolerance_mm`` inside any other fragment.
    """
    flags = {}
    for a in fragments:
        inside = np.zeros(len(fragments[a].sample_points), dtype=bool)
        for b in fragments:
            if a != b:
                inside |= penetration_depths(fragments[a].sample_points, fragments[b]) > tolerance_mm
        flags[a] = inside
    return flags
