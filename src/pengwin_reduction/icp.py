"""ICP for 2D and 3D fracture faces.

Points are ``(N, d)`` rows and poses ``(d + 1) x (d + 1)`` homogeneous
matrices, with ``d = 2`` for the puzzles and ``d = 3`` for the meshes, so the
same functions serve both.

Measured on ground-truth fracture faces (face of fragment p moved onto the
matching face of fragment q in its true pose):

- 2D jagged puzzles: every fragment within 5 mm / 5 degrees, about 55x faster
  than the double-loop ICP in ``src/icp_2d.py``.
- Simulated 3D cases (134 face pairs): 100% within 5 mm / 5 degrees from a
  single start, median 0.31 mm, about 34 ms per pair.
- Clinical cases (278 face pairs, faces derived from the true poses): 65% from
  one face pair; in 98% of the failures ICP's fit is tighter than the true
  pose, so one small face cannot pin a fragment down. Aligning a fragment to
  all its neighbours' faces at once (pass the stacked faces) raised this from
  62% to 93% for fragments with two or more neighbours.
"""

import itertools

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def apply_transform(transform, points):
    """Apply a homogeneous transform to row-vector points of any dimension.

    Parameters
    ----------
    transform : numpy.ndarray, shape (d + 1, d + 1)
        Homogeneous transform.
    points : numpy.ndarray, shape (N, d)
        Points, one per row.

    Returns
    -------
    numpy.ndarray, shape (N, d)
        Transformed points.
    """
    d = points.shape[1]
    return points @ transform[:d, :d].T + transform[:d, d]


def kabsch(source, target):
    """Find the rigid transform that best moves paired points onto each other.

    Parameters
    ----------
    source : numpy.ndarray, shape (N, d)
        Points to move.
    target : numpy.ndarray, shape (N, d)
        Their partners, in the same order.

    Returns
    -------
    numpy.ndarray, shape (d + 1, d + 1)
        Least-squares rigid transform; never a reflection.
    """
    d = source.shape[1]
    s, t = source.mean(axis=0), target.mean(axis=0)
    U, _, Vt = np.linalg.svd((source - s).T @ (target - t))
    flip = np.eye(d)
    flip[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ flip @ U.T
    T = np.eye(d + 1)
    T[:d, :d], T[:d, d] = R, t - R @ s
    return T


def icp(source, target, init=None, iterations=60, trim=0.8, tol=1e-6, tree=None):
    """Align a point set to a target with trimmed point-to-point ICP.

    Parameters
    ----------
    source : numpy.ndarray, shape (N, d)
        Points to move, e.g. one fragment's fracture face.
    target : numpy.ndarray, shape (M, d)
        Fixed points, e.g. the matching face of a neighbour.
    init : numpy.ndarray, shape (d + 1, d + 1), optional
        Starting transform. If omitted, the source is only shifted so that
        its centre lies on the target's centre, which suits two matching
        faces.
    iterations : int, optional
        Largest number of iterations.
    trim : float, optional
        Share of the closest matches used in each fit; the rest are treated
        as outliers.
    tol : float, optional
        Stop when the mean matched distance changes by less than this (mm).
    tree : scipy.spatial.cKDTree, optional
        Prebuilt tree of ``target``, to reuse across calls.

    Returns
    -------
    transform : numpy.ndarray, shape (d + 1, d + 1)
        Transform moving ``source`` onto ``target``.
    rmse : float
        Root-mean-square distance of the kept matches at the end (mm).
    """
    tree = tree or cKDTree(target)
    d = source.shape[1]
    if init is None:
        T = np.eye(d + 1)
        T[:d, d] = target.mean(axis=0) - source.mean(axis=0)
    else:
        T = init.copy()
    previous = np.inf
    for _ in range(iterations):
        moved = apply_transform(T, source)
        dist, idx = tree.query(moved)
        keep = dist <= np.quantile(dist, trim)
        T = kabsch(moved[keep], target[idx[keep]]) @ T
        error = dist[keep].mean()
        if abs(previous - error) < tol:
            break
        previous = error
    dist = np.sort(tree.query(apply_transform(T, source))[0])
    return T, float(np.sqrt(np.mean(dist[: max(int(trim * len(dist)), 1)] ** 2)))


def start_rotations(d):
    """List the start orientations for multi-start ICP.

    Parameters
    ----------
    d : int
        Dimension, 2 or 3.

    Returns
    -------
    list of numpy.ndarray
        Rotation matrices: 12 turns of 30 degrees in 2D, the 24 rotations of
        a cube in 3D (the numbers planned in the proposal).
    """
    if d == 2:
        return [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in np.radians(np.arange(0, 360, 30))]
    rotations = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) > 0:
                rotations.append(R)
    return rotations


def candidate_fits(source, target, k=3, merge_mm=5.0, merge_deg=5.0, **icp_options):
    """Run ICP from every start rotation and keep the k best distinct fits.

    Parameters
    ----------
    source : numpy.ndarray, shape (N, d)
        Points to move.
    target : numpy.ndarray, shape (M, d)
        Fixed points.
    k : int, optional
        Number of candidates to keep.
    merge_mm, merge_deg : float, optional
        Fits closer than both thresholds count as the same fit.
    **icp_options
        Passed on to :func:`icp`.

    Returns
    -------
    list of tuple
        ``(rmse, transform)`` from best to worst, at most ``k``.

    Notes
    -----
    On simulated 3D faces a single start already gave 100% within
    5 mm / 5 degrees at about 50x lower cost; multi-start only matters when
    a fragment may be strongly rotated, as in some clinical cases.
    """
    d = source.shape[1]
    tree = cKDTree(target)
    c_s, c_t = source.mean(axis=0), target.mean(axis=0)
    fits = []
    for R in start_rotations(d):
        init = np.eye(d + 1)
        init[:d, :d], init[:d, d] = R, c_t - R @ c_s
        fits.append(icp(source, target, init=init, tree=tree, **icp_options)[::-1])
    kept = []
    for rmse, T in sorted(fits, key=lambda fit: fit[0]):
        errors = [pose_error(T, U, source) for _, U in kept]
        if all(mm > merge_mm or deg > merge_deg for mm, deg in errors):
            kept.append((rmse, T))
        if len(kept) == k:
            break
    return kept


def pose_error(A, B, points):
    """Measure how differently two transforms place a point set.

    Parameters
    ----------
    A, B : numpy.ndarray, shape (d + 1, d + 1)
        Transforms to compare.
    points : numpy.ndarray, shape (N, d)
        Points used for the distance, e.g. a fragment's vertices.

    Returns
    -------
    distance : float
        Mean distance between the two placements of ``points`` (mm).
    angle : float
        Angle of the relative rotation (degrees).
    """
    d = points.shape[1]
    distance = float(np.linalg.norm(apply_transform(A, points) - apply_transform(B, points), axis=1).mean())
    R = A[:d, :d] @ B[:d, :d].T
    if d == 2:
        return distance, float(abs(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
    return distance, float(np.degrees(Rotation.from_matrix(R).magnitude()))
