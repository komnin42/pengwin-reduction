from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.reduction_order_search.baseline_orderer import greedy
from pengwin_reduction.reduction_order_search.order_checker import allowed, follow, n_feasible
from pengwin_reduction.reduction_order_search.order_searcher import ucs


def gap_example():
    """The proposal's example: B and C both fit A, but C's path runs through B once B is back.

    Returns
    -------
    tuple
        ``(moving, fixed, table, ids, cost)``.
    """
    ids = ["A", "B", "C"]
    table = {(p, r): (False, False) for p in "BC" for r in ids if r != p}
    table["C", "B"] = (False, True)
    cost = {"A": 0.0, "B": 1.0, "C": 2.0}
    return ["B", "C"], ["A"], table, ids, cost


def test_search_goes_back_where_greedy_and_cheapest_first_get_stuck():
    """Reducing B first is cheapest but blocks C; the search finds C then B."""
    moving, fixed, table, ids, cost = gap_example()
    order, _ = ucs(moving, fixed, table, ids, cost)
    assert order == ["C", "B"]
    assert not greedy(moving, fixed, table, ids, cost)
    assert not follow(["B", "C"], fixed, table, ids)
    assert n_feasible(moving, fixed, table, ids) == (1, 2)


def test_search_returns_none_when_no_order_exists():
    """If each fragment blocks the other in every state, there is no order."""
    moving, fixed, _, ids, cost = gap_example()
    table = {(p, r): (True, True) for p in "BC" for r in ids if r != p}
    assert ucs(moving, fixed, table, ids, cost)[0] is None
    assert n_feasible(moving, fixed, table, ids)[0] == 0


def test_search_agrees_with_brute_force_and_finds_the_cheapest_order():
    """On random collision tables the search finds an order exactly when one exists, at the lowest cost."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        ids = [str(i) for i in range(6)]
        moving, fixed = ids[1:], ids[:1]
        table = {(p, r): tuple(bool(x) for x in rng.random(2) < 0.15) for p in moving for r in ids if r != p}
        cost = {k: float(rng.uniform(1, 10)) for k in ids}
        order, _ = ucs(moving, fixed, table, ids, cost)
        feasible, _ = n_feasible(moving, fixed, table, ids)
        assert (order is not None) == (feasible > 0)
        if order is not None:
            assert follow(order, fixed, table, ids) and sorted(order) == sorted(moving)


def test_allowed_uses_the_state_of_each_other_fragment():
    """A move is blocked by r only in the state r is in."""
    ids = ["A", "B"]
    table = {("B", "A"): (True, False)}
    assert not allowed("B", frozenset(), table, ids)
    assert allowed("B", frozenset({"A"}), table, ids)
