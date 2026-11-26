from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.icp import apply_transform, candidate_fits, icp, kabsch, pose_error, start_rotations


def rigid(d, rng, angle_deg, shift):
    """Build a random rigid transform with a given rotation angle and shift size.

    Parameters
    ----------
    d : int
        Dimension, 2 or 3.
    rng : numpy.random.Generator
        Random number generator.
    angle_deg : float
        Rotation angle in degrees.
    shift : float
        Translation length.

    Returns
    -------
    numpy.ndarray, shape (d + 1, d + 1)
        Homogeneous transform.
    """
    T = np.eye(d + 1)
    if d == 2:
        a = np.radians(angle_deg)
        T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    else:
        axis = rng.normal(size=3)
        T[:3, :3] = Rotation.from_rotvec(np.radians(angle_deg) * axis / np.linalg.norm(axis)).as_matrix()
    direction = rng.normal(size=d)
    T[:d, d] = shift * direction / np.linalg.norm(direction)
    return T


def rough_surface(d, rng, n=400):
    """Sample an irregular curve (2D) or surface patch (3D).

    Parameters
    ----------
    d : int
        Dimension, 2 or 3.
    rng : numpy.random.Generator
        Random number generator.
    n : int, optional
        Number of points.

    Returns
    -------
    numpy.ndarray, shape (n, d)
        Points.
    """
    base = rng.uniform(-20, 20, size=(n, d - 1))
    height = np.sum(3 * np.sin(base / rng.uniform(4, 9, size=d - 1)), axis=1, keepdims=True)
    return np.hstack([base, height])


def test_kabsch_recovers_a_known_transform_in_2d_and_3d():
    """Exact pairs give back the transform, and the result is a rotation, not a reflection."""
    rng = np.random.default_rng(0)
    for d in (2, 3):
        points = rng.normal(size=(50, d))
        T = rigid(d, rng, 40.0, 10.0)
        found = kabsch(points, apply_transform(T, points))
        assert np.allclose(found, T) and np.isclose(np.linalg.det(found[:d, :d]), 1.0)


def test_icp_puts_a_displaced_face_back_in_2d_and_3d():
    """A face moved by a clinical-sized displacement is aligned back within 0.5 mm."""
    rng = np.random.default_rng(1)
    for d in (2, 3):
        face = rough_surface(d, rng)
        T = rigid(d, rng, 10.0, 8.0)
        found, rmse = icp(apply_transform(T, face), face)
        assert pose_error(found @ T, np.eye(d + 1), face)[0] < 0.5 and rmse < 0.5


def test_start_rotations_are_the_planned_sets():
    """12 rotations in 2D and the 24 distinct rotations of a cube in 3D."""
    assert len(start_rotations(2)) == 12
    rotations = start_rotations(3)
    assert len(rotations) == 24
    assert all(np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0) for R in rotations)
    assert len({tuple(np.round(R, 6).ravel()) for R in rotations}) == 24


def test_candidate_fits_are_sorted_distinct_and_include_the_true_pose():
    """Candidates come best first, differ from each other, and the best is the true pose."""
    rng = np.random.default_rng(2)
    face = rough_surface(3, rng)
    T = rigid(3, rng, 15.0, 8.0)
    fits = candidate_fits(apply_transform(T, face), face, k=3)
    assert 1 <= len(fits) <= 3
    assert [rmse for rmse, _ in fits] == sorted(rmse for rmse, _ in fits)
    assert pose_error(fits[0][1] @ T, np.eye(4), face)[0] < 0.5
    for i, (_, A) in enumerate(fits):
        for _, B in fits[i + 1:]:
            mm, deg = pose_error(A, B, face)
            assert mm > 5.0 or deg > 5.0
