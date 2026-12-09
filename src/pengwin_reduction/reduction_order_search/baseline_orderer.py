"""Simple reduction orders the search is compared with: by size, and greedy by cost."""

from .order_checker import allowed


def size_order(moving, size, largest_first=True):
    """Order the moving fragments by size.

    Parameters
    ----------
    moving : list of str
        Fragments that have to move back.
    size : dict of str to float
        Fragment size (vertex count in 3D, area in 2D).
    largest_first : bool, optional
        Largest first if True, smallest first otherwise.

    Returns
    -------
    list of str
        The order; ties keep the order of ``moving``.
    """
    return sorted(moving, key=size.get, reverse=largest_first)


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
