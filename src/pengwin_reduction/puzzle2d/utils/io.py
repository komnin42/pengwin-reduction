"""Read and write 2D puzzles in the same layout as the 3D cases."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np


def make_run_dir(root, level):
    """Create a uniquely named directory for one generation run.

    Parameters
    ----------
    root : str or pathlib.Path
        Parent directory.
    level : str
        Puzzle level, ``"simple"`` or ``"jagged"``.

    Returns
    -------
    pathlib.Path
        New directory ``root/2D_puzzles_<level>_yy_mm_dd_hh_mm_ss``, with
        ``_1``, ``_2``, ... appended if a run started in the same second.
    """
    base = Path(root) / datetime.now().strftime(f"2D_puzzles_{level}_%y_%m_%d_%H_%M_%S")
    path, n = base, 1
    while path.exists():
        path, n = base.with_name(f"{base.name}_{n}"), n + 1
    path.mkdir(parents=True)
    return path


def save_puzzle(directory, fragments, plan, faces=None):
    """Write one puzzle as ``fragments.npz``, ``plan_pl_gt.json`` and optionally ``faces.npz``.

    Parameters
    ----------
    directory : str or pathlib.Path
        Puzzle directory; created if missing.
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    faces : dict of str to numpy.ndarray, optional
        ``"k_to_j"`` to the points of fragment ``k`` that touch fragment
        ``j``, shape ``(M, 2)``. Not written if None.

    Returns
    -------
    pathlib.Path
        The puzzle directory.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "fragments.npz", **fragments)
    if faces is not None:
        np.savez(directory / "faces.npz", **faces)
    entries = [{"fragment_id": k, "transformation": plan[k].tolist()} for k in fragments]
    (directory / "plan_pl_gt.json").write_text(json.dumps(entries, indent=2) + "\n")
    return directory


def load_puzzle(directory):
    """Read a puzzle written by :func:`save_puzzle`.

    Parameters
    ----------
    directory : str or pathlib.Path
        Puzzle directory.

    Returns
    -------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``.
    faces : dict of str to numpy.ndarray
        ``"k_to_j"`` to the points of fragment ``k`` that touch fragment
        ``j``, shape ``(M, 2)``; empty if the puzzle was saved without faces.
    """
    directory = Path(directory)
    with np.load(directory / "fragments.npz") as data:
        fragments = {k: data[k] for k in data.files}
    faces = {}
    if (directory / "faces.npz").exists():
        with np.load(directory / "faces.npz") as data:
            faces = {k: data[k] for k in data.files}
    entries = json.loads((directory / "plan_pl_gt.json").read_text())
    plan = {e["fragment_id"]: np.asarray(e["transformation"]) for e in entries}
    return fragments, plan, faces
