"""Is a reduction order collision-free, and how many orders are?

Everything works on a collision table: ``table[p, r]`` is ``(collides while r is
still fractured, collides once r is reduced)`` for a moving fragment ``p`` and any
other fragment ``r`` (built by ``collision_detection_2d`` or ``collision_detection_3d``).
"""

import itertools
import math

import numpy as np


def allowed(p, done, table, fragment_ids):
    """Check whether fragment p can move back while the fragments in ``done`` are back.

    Parameters
    ----------
    p : str
        Fragment to move.
    done : frozenset of str
        Fragments already reduced, the fixed ones included.
    table : dict of tuple to tuple of bool
        Collision table, see the module docstring.
    fragment_ids : iterable of str
        All fragment ids.

    Returns
    -------
    bool
        True if the move collides with nothing.
    """
    return not any(table[p, r][r in done] for r in fragment_ids if r != p)


def first_block(order, fixed, table, fragment_ids):
    """Find the first move of an order that collides, and what it collides with.

    Parameters
    ----------
    order : sequence of str
        Reduction order, e.g. largest first.
    fixed : iterable of str
        Fragments that never move.
    table : dict of tuple to tuple of bool
        Collision table.
    fragment_ids : iterable of str
        All fragment ids; the first blocking fragment in this order is reported.

    Returns
    -------
    tuple of str or None
        ``(blocked fragment, blocking fragment)``, or None if the order is collision-free.
    """
    done = frozenset(fixed)
    for p in order:
        for r in fragment_ids:
            if r != p and table[p, r][r in done]:
                return p, r
        done = done | {p}
    return None


def follow(order, fixed, table, fragment_ids):
    """Check whether a fixed reduction order is collision-free.

    Parameters
    ----------
    order : sequence of str
        Reduction order, e.g. largest first.
    fixed : iterable of str
        Fragments that never move.
    table : dict of tuple to tuple of bool
        Collision table.
    fragment_ids : iterable of str
        All fragment ids.

    Returns
    -------
    bool
        True if every move in the order is allowed.
    """
    return first_block(order, fixed, table, fragment_ids) is None


def n_feasible(moving, fixed, table, fragment_ids, max_orders=None, seed=0):
    """Count collision-free orders by trying all of them, or a random sample if there are too many.

    Parameters
    ----------
    moving : list of str
        Fragments that have to move back.
    fixed : iterable of str
        Fragments that never move.
    table : dict of tuple to tuple of bool
        Collision table.
    fragment_ids : iterable of str
        All fragment ids.
    max_orders : int, optional
        With more orders than this, test this many random orders instead. Default: all orders.
    seed : int, optional
        Seed of the random sample.

    Returns
    -------
    feasible : int
        Number of collision-free orders tried.
    total : int
        Number of orders tried.
    """
    if max_orders is None or math.factorial(len(moving)) <= max_orders:
        orders = list(itertools.permutations(moving))
    else:
        rng = np.random.default_rng(seed)
        orders = [tuple(rng.permutation(moving)) for _ in range(max_orders)]
    return sum(follow(o, fixed, table, fragment_ids) for o in orders), len(orders)
