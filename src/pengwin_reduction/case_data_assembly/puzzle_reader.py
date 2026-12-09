"""Read 2D puzzles written by ``case_generation_2d``."""

from pathlib import Path

import numpy as np

from .plan_reader import load_plan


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
    plan = load_plan(directory / "plan_pl_gt.json")
    return fragments, plan, faces
