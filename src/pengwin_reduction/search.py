"""Search for a collision-free reduction order, plus the baselines it is compared with.

All functions work on a collision table, so they are the same for 2D puzzles
and 3D meshes: ``table[p, r]`` is ``(collides while r is still fractured,
collides once r is reduced)`` for a moving fragment ``p`` and any other
fragment ``r``. 2D tables come from
``pengwin_reduction.puzzle2d.utils.collision.collision_table``; 3D tables from
``tools/benchmarks/search_benchmark.py``.

Whether p can move depends only on which fragments are already back, not on
the order they came back in, so the search state is the set of reduced
fragments: at most ``2**n`` states instead of ``n!`` orders.

Measured with known final positions (2 mm penetration depth in 3D):

- Simulated 3D cases (21): search found an order in 12 (all that exist),
  largest first 9, smallest first 7, greedy 9, random 8.1 expected.
- Clinical cases (40): search 25 (all that exist), largest first 11, smallest
  first 13, greedy 16, random 12.5 expected; up to 12 moving fragments,
  at most 384 states expanded instead of 479 million orders.
"""

import heapq
import itertools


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


def ucs(moving, fixed, table, fragment_ids, cost):
    """Find the cheapest collision-free reduction order with uniform-cost search.

    Parameters
    ----------
    moving : list of str
        Fragments that have to move back.
    fixed : iterable of str
        Fragments that never move (the reference and any undisplaced ones).
    table : dict of tuple to tuple of bool
        Collision table, see the module docstring.
    fragment_ids : iterable of str
        All fragment ids.
    cost : dict of str to float
        Cost of moving each fragment back, e.g. how far its points travel.

    Returns
    -------
    order : list of str or None
        Cheapest collision-free order, or None if none exists.
    expanded : int
        Number of states taken off the frontier.
    """
    start = frozenset(fixed)
    goal = start | frozenset(moving)
    frontier, best, counter, expanded = [(0.0, 0, start, [])], {start: 0.0}, itertools.count(1), 0
    while frontier:
        g, _, done, order = heapq.heappop(frontier)
        if g > best.get(done, float("inf")):
            continue
        expanded += 1
        if done == goal:
            return order, expanded
        for p in moving:
            if p not in done and allowed(p, done, table, fragment_ids):
                nxt, g2 = done | {p}, g + cost[p]
                if g2 < best.get(nxt, float("inf")):
                    best[nxt] = g2
                    heapq.heappush(frontier, (g2, next(counter), nxt, order + [p]))
    return None, expanded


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
    done = frozenset(fixed)
    for p in order:
        if not allowed(p, done, table, fragment_ids):
            return False
        done = done | {p}
    return True


def greedy(moving, fixed, table, fragment_ids, cost):
    """Always move the cheapest fragment that can move, never going back.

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
    cost : dict of str to float
        Cost of moving each fragment back.

    Returns
    -------
    bool
        True if greedy reduces every fragment.
    """
    done = frozenset(fixed)
    while not done >= set(moving):
        options = [p for p in moving if p not in done and allowed(p, done, table, fragment_ids)]
        if not options:
            return False
        done = done | {min(options, key=cost.get)}
    return True


def n_feasible(moving, fixed, table, fragment_ids):
    """Count collision-free orders by trying all of them.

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

    Returns
    -------
    feasible : int
        Number of collision-free orders.
    total : int
        Number of orders tried.
    """
    orders = list(itertools.permutations(moving))
    return sum(follow(o, fixed, table, fragment_ids) for o in orders), len(orders)
