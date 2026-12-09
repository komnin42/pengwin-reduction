"""The collision table of a 2D puzzle: which move collides with which fragment, in which state.

``table[p, r]`` is ``(collides while r is still fractured, collides once r is
reduced)`` for a moving fragment ``p`` and every other fragment ``r``; the order
search only needs this table.
"""

from shapely.geometry import Polygon

from ..point_geometry.moving_fragment_checker import moving_fragments
from ..point_geometry.point_transformer import apply_transform
from .move_collision_checker import collides
from .path_interpolator import straight_path


def collision_table(fragments, plan, steps=20, tol=1.0):
    """Test every move against every other fragment in both of its states.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N_i, 2)``.
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-reduced transform, shape ``(3, 3)``.
    steps : int, optional
        Number of intervals per path.
    tol : float, optional
        Tolerated overlap area in square millimetres.

    Returns
    -------
    moving : list of str
        Ids of fragments that move (more than 1 mm or 1 degree).
    table : dict of tuple to tuple of bool
        See the module docstring.
    """
    moving = moving_fragments(fragments, plan)
    table = {}
    for p in moving:
        path = straight_path(plan[p], fragments[p].mean(axis=0), steps)
        for r in fragments:
            if r != p:
                states = [Polygon(fragments[r]), Polygon(apply_transform(plan[r], fragments[r]))]
                table[p, r] = tuple(collides(fragments[p], path, s, tol) for s in states)
    return moving, table
