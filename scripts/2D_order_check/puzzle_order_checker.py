"""Count collision-free reduction orders of 2D puzzles (2D version of clinical_order_checker.py)."""

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.reduction_order_search.puzzle_order_summarizer import order_report
from pengwin_reduction.case_data_assembly.puzzle_reader import load_puzzle


def main(argv=None):
    """Print an order report for every puzzle below a directory.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    list of dict
        One report per puzzle, with its directory under ``"puzzle"``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="run directory or single puzzle directory")
    parser.add_argument("--tol", type=float, default=1.0, help="tolerated overlap area in mm^2")
    parser.add_argument("--steps", type=int, default=20, help="poses per path")
    args = parser.parse_args(argv)
    reports = []
    for plan_path in sorted(args.path.rglob("plan_pl_gt.json")):
        fragments, plan, _ = load_puzzle(plan_path.parent)
        report = {"puzzle": plan_path.parent.name, **order_report(fragments, plan, args.steps, args.tol)}
        reports.append(report)
        print(f"{report['puzzle']}: {report['n_feasible']:3d}/{report['n_orders']:3d} orders feasible, "
              f"largest first {'ok' if report['largest_first_ok'] else 'blocked'}, "
              f"smallest first {'ok' if report['smallest_first_ok'] else 'blocked'}")
    order_matters = sum(r["n_feasible"] < r["n_orders"] for r in reports)
    print(f"Order matters in {order_matters} of {len(reports)} puzzles")
    return reports


if __name__ == "__main__":
    main()
