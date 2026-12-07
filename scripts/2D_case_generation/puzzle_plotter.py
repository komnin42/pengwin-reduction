"""Show one 2D puzzle: fractured fragments and the ground-truth reduction."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.case_data_assembly.puzzle_reader import load_puzzle
from pengwin_reduction.case_generation_2d.puzzle_plotter import plot_puzzle


def main(argv=None):
    """Plot a puzzle on screen or to a file.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("puzzle", type=Path, help="puzzle directory with fragments.npz and plan_pl_gt.json")
    parser.add_argument("--save", type=Path, help="write the figure here instead of showing it")
    args = parser.parse_args(argv)
    fragments, plan, _ = load_puzzle(args.puzzle)
    fig = plot_puzzle(fragments, plan, title=args.puzzle.name)
    if args.save:
        fig.savefig(args.save, dpi=100)
    else:
        plt.show()


if __name__ == "__main__":
    main()
