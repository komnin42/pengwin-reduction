"""Read a reduction plan: one fractured-to-reduced transform per fragment.

Plans are ``plan_pl_gt.json`` files, in the clinical data, our generated 3D
cases and the 2D puzzles alike.
"""

import json

import numpy as np


def load_plan(path):
    """Read a reduction plan.

    Parameters
    ----------
    path : str or pathlib.Path
        ``plan_pl_gt.json``: a list of ``{"fragment_id", "transformation"}``.

    Returns
    -------
    dict of str to numpy.ndarray
        Fragment id to its fractured-to-reduced transform, shape ``(4, 4)``
        in 3D or ``(3, 3)`` for the 2D puzzles.
    """
    with open(path) as f:
        return {str(entry["fragment_id"]): np.asarray(entry["transformation"], dtype=float) for entry in json.load(f)}
