"""A* reduction-order search with known fragment destinations."""

from heapq import heappop, heappush
from itertools import count

from .order_checker import allowed


def astar(moving, fixed, table, fragment_ids, cost):
    """Find a collision-free order using the same inputs as order_searcher.ucs.

    Return the order (or None if no order is feasible) and the number of states
    popped from the queue, including the start and the goal if reached.

    Each moving fragment moves once at a fixed cost, so all complete orders cost the
    same. The number of remaining moves times the cheapest move cost gives
    a lower bound on the remaining cost.
    """
    start = frozenset(fixed)
    moving = tuple(fragment for fragment in moving if fragment not in start)
    fragment_ids = tuple(fragment_ids)
    goal = start.union(moving)

    # For example, if table["C", "B"][1] is true, B at its target blocks C.
    # C must therefore be placed before B.
    prerequisites = {
        fragment: {
            other for other in moving
            if other != fragment and table[other, fragment][1]
        }
        for fragment in moving
    }
    min_move_cost = min((cost[fragment] for fragment in moving), default=0.0)
    # Heap entries hold (g + h, negative depth, insertion order, g, placed, order).
    # Ties go to the deeper state first, then to the state queued earlier.
    frontier = [(len(moving) * min_move_cost, 0, 0, 0.0, start, [])]
    seen = {start}
    sequence = count(1)
    states_popped = 0
    while frontier:
        _, _, _, path_cost, placed, order = heappop(frontier)
        states_popped += 1
        if placed == goal:
            return order, states_popped
        # A fixed fragment that blocks a path will block it for every order.
        if placed == start and any(
            table[fragment, anchor][1] for fragment in moving for anchor in start
        ):
            return None, states_popped

        for fragment in moving:
            if fragment in placed or not prerequisites[fragment].issubset(placed):
                continue
            if not allowed(fragment, placed, table, fragment_ids):
                continue
            successor = placed | {fragment}
            # Every order that reaches this set has the same cost and future moves.
            if successor in seen:
                continue
            seen.add(successor)

            next_order = order + [fragment]
            g = path_cost + cost[fragment]
            h = (len(goal) - len(successor)) * min_move_cost
            heappush(frontier, (g + h, -len(next_order), next(sequence), g, successor, next_order))
    return None, states_popped
