"""Load 2D puzzles and 3D cases into one form for the benchmarks."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "tools/clinic_dataset_analysis")]

from order_matters import load_obj, voxel_sample
from pengwin_reduction.synthetic_fracture import apply_transform
from pengwin_reduction.puzzle2d.utils.io import load_puzzle


def find_cases(root):
    """List the case folders below a directory.

    Parameters
    ----------
    root : str or pathlib.Path
        A 2D puzzle run or a folder of 3D cases (simulated or clinical).

    Returns
    -------
    list of pathlib.Path
        Folders holding a ``plan_pl_gt.json``, sorted.
    """
    return sorted(p.parent for p in Path(root).rglob("plan_pl_gt.json"))


def load_case(case, contact_mm=2.0, sample_mm=1.5, min_points=50):
    """Load fragments, true plan and ground-truth fracture faces of one case.

    Parameters
    ----------
    case : pathlib.Path
        A 2D puzzle folder (``fragments.npz``) or a 3D case folder
        (``peripelvic-fracture-fragments.obj``), both with ``plan_pl_gt.json``.
    contact_mm : float, optional
        3D only: vertices closer than this to another fragment in the true
        reduced pose count as a fracture face.
    sample_mm : float, optional
        3D only: voxel size used to thin out the vertices.
    min_points : int, optional
        3D only: smallest face kept.

    Returns
    -------
    fragments : dict of str to numpy.ndarray
        Fragment points in the fractured pose, shape ``(N_i, d)``.
    plan : dict of str to numpy.ndarray
        True fractured-to-reduced transforms, shape ``(d + 1, d + 1)``.
    faces : dict of tuple to numpy.ndarray
        ``(p, q)`` to the points of p (fractured pose) touching q when
        reduced. 2D puzzles need ``--faces``; 3D faces are derived from the
        true poses, since the meshes carry no labels.
    """
    if (case / "fragments.npz").exists():
        fragments, plan, faces = load_puzzle(case)
        return fragments, plan, {tuple(key.split("_to_")): points for key, points in faces.items()}
    meshes = load_obj(case / "peripelvic-fracture-fragments.obj")
    gt = {e["fragment_id"]: np.asarray(e["transformation"]) for e in json.loads((case / "plan_pl_gt.json").read_text())}
    plan = {k: gt.get(k, np.eye(4)) for k in meshes}
    fragments = {k: voxel_sample(V, sample_mm) for k, (V, F) in meshes.items()}
    reduced = {k: apply_transform(plan[k], P) for k, P in fragments.items()}
    trees = {k: cKDTree(P) for k, P in reduced.items()}
    faces = {}
    for p in fragments:
        for q in fragments:
            if p != q:
                near = trees[q].query(reduced[p], distance_upper_bound=contact_mm)[0] < np.inf
                if near.sum() >= min_points:
                    faces[p, q] = fragments[p][near]
    return fragments, plan, faces
