"""Assemble a case from its files: everything the collision checks, order search and ICP need.

    find_cases            case folders below a directory (2D puzzles or 3D cases)
    assemble_mesh_case    3D case: prepared fragments, full plan, moving fragments
    load_case             2D or 3D case as points with ground-truth fracture faces
"""

import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..collision_detection_3d.penetration_depth_estimator import PreparedFragment
from ..point_geometry.moving_fragment_checker import moving_fragments
from ..point_geometry.point_sampler import voxel_sample
from ..point_geometry.point_transformer import apply_transform
from .mesh_reader import load_obj
from .plan_reader import load_plan
from .puzzle_reader import load_puzzle

FRACTURED_OBJ = "peripelvic-fracture-fragments.obj"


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


def assemble_mesh_case(case_dir):
    """Load a 3D case ready for the collision checks.

    Parameters
    ----------
    case_dir : str or pathlib.Path
        Case folder with ``plan_pl_gt.json`` and the fractured OBJ
        (``peripelvic-fracture-fragments.obj``; in a folder without it, the
        first OBJ by name).

    Returns
    -------
    fragments : dict of str to PreparedFragment
        Fragments in their fractured pose, ready for depth queries.
    plan : dict of str to numpy.ndarray
        Fractured-to-reduced transform of every fragment, ``(4, 4)``; the
        identity for fragments the plan leaves out.
    moving : list of str
        Fragments that move more than 1 mm or 1 degree.
    """
    objs = sorted(f for f in os.listdir(case_dir) if f.endswith(".obj"))
    obj = FRACTURED_OBJ if FRACTURED_OBJ in objs else objs[0]
    fragments = {k: PreparedFragment(k, V, F) for k, (V, F) in load_obj(os.path.join(case_dir, obj)).items()}
    gt = load_plan(os.path.join(case_dir, "plan_pl_gt.json"))
    plan = {k: gt.get(k, np.eye(4)) for k in fragments}
    moving = moving_fragments({k: f.sample_points for k, f in fragments.items()}, plan)
    return fragments, plan, moving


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
    meshes = load_obj(case / FRACTURED_OBJ)
    gt = load_plan(case / "plan_pl_gt.json")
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
