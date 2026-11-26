"""Outlines that 2D puzzles are cut from: random convex polygons.

Every function returns an ``(N, 2)`` outline in millimetres, first vertex not
repeated, so the rest of the pipeline does not care where it came from. Code
that treats the array as a loop (e.g. ``np.roll`` to get each point's
neighbour) joins the last row back to the first; a repeated first vertex
would make that edge zero-length and give NaN edge normals, which
point-to-line ICP needs.

random_convex_polygon
    Random convex polygon with straight edges and sharp corners, densified
    to ~1 mm point spacing by ``densify``; reasoning in its docstring.
"""

import numpy as np
from scipy.spatial import ConvexHull


def random_convex_polygon(rng, radius=50.0, n_points=8, min_radius_fraction=0.6, spacing=1.0):
    """Create a random convex polygon with points along its edges.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    radius : float, optional
        Largest distance of a corner from the center in millimetres.
    n_points : int, optional
        Number of random points the convex hull is taken of; the polygon has
        at most this many corners.
    min_radius_fraction : float, optional
        Smallest distance of a random point from the center, as a fraction of
        ``radius``.
    spacing : float, optional
        Largest distance between consecutive outline points in millimetres.

    Returns
    -------
    numpy.ndarray, shape (N, 2)
        Counter-clockwise outline, corners included, first vertex not repeated.

    Notes
    -----
    One random point is placed in each of ``n_points`` equal angle sectors,
    at a random radius between ``min_radius_fraction * radius`` and
    ``radius``, and the polygon is their convex hull.

    Why a convex hull: it is always a valid, non-self-intersecting polygon
    with its corners in counter-clockwise order, with no extra checks.

    Why one point per sector: with fully random angles all points can land on
    one side, giving a thin sliver that does not contain the center. One
    point per sector spreads the corners around, so polygons have a similar
    size every time.

    Why random radii: points closer to the center than the line between
    their neighbours fall inside the hull and drop out, so the number of
    corners varies (5-8 with the defaults, mostly 7-8) and the edges have
    different lengths and angles.

    Why points along the edges: a polygon is defined by its few corners, but
    ICP, the collision checks and the contact labels need points along every
    edge. Edges are split every ``spacing`` mm, matching the 1 mm spacing of
    the cut lines in ``fracture.py``.

    Note for ICP: points along a straight edge only constrain the fit across
    the edge, not along it, much like an arc of a circle. The corners and the
    cuts are what pin a fragment in place.

    Defaults (chosen by judgement, not tuned): ``radius=50`` and
    ``min_radius_fraction=0.6`` make polygons 60-100 mm across, roughly the
    size of a pelvis bone cross-section; ``n_points=8`` gives enough corners to tell fragments apart.
    """
    angles = (np.arange(n_points) + rng.uniform(0.0, 1.0, n_points)) * 2.0 * np.pi / n_points
    radii = radius * rng.uniform(min_radius_fraction, 1.0, n_points)
    points = radii[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    return densify(points[ConvexHull(points).vertices], spacing)


def densify(corners, spacing=1.0):
    """Add evenly spaced points along every edge of a closed polygon.

    Parameters
    ----------
    corners : numpy.ndarray, shape (K, 2)
        Polygon corners in order, first corner not repeated.
    spacing : float, optional
        Largest distance between consecutive points in millimetres.

    Returns
    -------
    numpy.ndarray, shape (N, 2)
        Outline that starts each edge at its corner, first point not repeated.
    """
    parts = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        n = max(int(np.ceil(np.linalg.norm(end - start) / spacing)), 1)
        parts.append(start + np.arange(n)[:, None] / n * (end - start))
    return np.vstack(parts)
