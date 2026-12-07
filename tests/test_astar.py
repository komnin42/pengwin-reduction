import importlib.util
from pathlib import Path
from random import Random

import numpy as np


from pengwin_reduction.reduction_order_search.astar_order_searcher import astar
from pengwin_reduction.case_generation_2d.puzzle_writer import save_puzzle
from pengwin_reduction.reduction_order_search.order_checker import follow, n_feasible
from pengwin_reduction.reduction_order_search.order_searcher import ucs

# The benchmark is a script, not part of the package: load it from its file.
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "order_benchmark" / "order_benchmark_runner.py"
_spec = importlib.util.spec_from_file_location("order_benchmark_runner", _SCRIPT)
order_benchmark_runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(order_benchmark_runner)


def test_final_blocker_is_pruned_and_start_blocker_can_move_away():
    ids = ["A", "B", "C"]
    moving, fixed = ids[1:], ids[:1]
    cost = {"B": 1.0, "C": 2.0}
    table = {(p, r): (False, False) for p in moving for r in ids if p != r}
    table["C", "B"] = (False, True)  # placing B first would trap C
    args = (moving, fixed, table, ids, cost)
    assert astar(*args) == (["C", "B"], 3)
    assert ucs(*args)[1] == 4
    table["C", "B"] = (True, False)  # B starts in the way, then clears the path
    assert astar(*args)[0] == ["B", "C"]
    table["B", "C"] = (True, False)  # each now needs the other to move first
    assert astar(*args)[0] is None


def test_fixed_anchor_and_already_complete_case():
    assert astar([], ["A"], {}, ["A"], {}) == ([], 1)
    for flags, expected in [((True, False), ["B"]), ((False, True), None)]:
        assert astar(["B"], ["A"], {("B", "A"): flags}, ["A", "B"], {"B": 0})[0] == expected


def test_cost_bound_reaches_goal_early_even_without_blockers():
    ids = ["A", "B", "C"]
    moving = ids[1:]
    table = {(p, r): (False, False) for p in moving for r in ids if p != r}
    args = (moving, ["A"], table, ids, {"B": 5.0, "C": 2.0})
    assert astar(*args) == (["C", "B"], 3)
    assert ucs(*args)[1] == 4


def test_astar_agrees_with_exhaustive_orders():
    rng = Random(42)
    ids = list("ABCDEF")
    moving, fixed = ids[1:], ids[:1]
    for _ in range(150):
        table = {(p, r): (rng.random() < 0.12, rng.random() < 0.12)
                 for p in moving for r in ids if p != r}
        costs = {p: rng.choice([0.0, 0.25, 1.0, 2.5]) for p in moving}
        order, expanded = astar(moving, fixed, table, ids, costs)
        feasible, _ = n_feasible(moving, fixed, table, ids)
        assert (order is not None) == (feasible > 0)
        assert 1 <= expanded <= 2 ** len(moving)
        if order is not None:
            assert sorted(order) == moving and follow(order, fixed, table, ids)


def test_benchmark_only_adds_astar_results_when_requested(tmp_path, capsys):
    square = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
    fragments = {"A": square, "B": square + [4, 4], "C": square + [8, 0]}
    plan = {p: np.eye(3) for p in fragments}
    plan["B"][:2, 2] = [0, -4]
    plan["C"][:2, 2] = [-6, 0]
    save_puzzle(tmp_path / "example", fragments, plan)

    baseline = order_benchmark_runner.main([str(tmp_path)])
    baseline_lines = capsys.readouterr().out.splitlines()
    assert baseline == dict(search=1, largest_first=0, smallest_first=0, greedy=0,
                            exists=1, order_matters=1, random=0.5)
    assert len(baseline_lines) == 4

    comparison = order_benchmark_runner.main([str(tmp_path), "--with-astar"])
    assert comparison == {**baseline, "astar": 1, "ucs_expanded": 4, "astar_expanded": 3}
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:4] == baseline_lines[1:]  # first line includes wall time
    assert lines[4:] == ["cases solved: A* 1/1, UCS 1/1", "states popped (total): A* 3, UCS 4"]
