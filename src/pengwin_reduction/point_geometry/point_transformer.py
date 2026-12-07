"""Move points with a homogeneous transform.

Points are row vectors of shape ``(N, d)`` and transforms are homogeneous
``(d + 1, d + 1)`` matrices, with ``d = 2`` for the puzzles and ``d = 3`` for
the meshes, so the same function serves both.
"""


def apply_transform(transform, points):
    """Apply a homogeneous transform to row-vector points of any dimension.

    Parameters
    ----------
    transform : numpy.ndarray, shape (d + 1, d + 1)
        Homogeneous transform, e.g. a fractured-to-reduced matrix from ``plan_pl_gt.json``.
    points : numpy.ndarray, shape (N, d)
        Points, one per row.

    Returns
    -------
    numpy.ndarray, shape (N, d)
        Transformed points, ``points @ R.T + t``.
    """
    d = points.shape[1]
    return points @ transform[:d, :d].T + transform[:d, d]
