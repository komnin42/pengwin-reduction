"""Generate a run of 2D fracture puzzles at one of two levels of complexity.

    python -m pengwin_reduction.puzzle2d simple --n 50 --faces
    python -m pengwin_reduction.puzzle2d jagged --n 50 --fragments 3 4 --faces

Levels:
    simple  random convex polygons cut along straight lines; the reduction
            order almost never matters, useful to check ICP
    jagged  random convex polygons cut along rough fracture lines shaped like
            PENGWIN's simulated fracture surfaces; the proposal's 2D dataset
            (50 polygons, 3-4 pieces, jagged cuts)

Output of one run::

    <output>/2D_puzzles_<level>_yy_mm_dd_hh_mm_ss/
        run.json                 level, settings and per-puzzle seeds
        puzzle_000/
            fragments.npz        fragment id -> (N, 2) outline, fractured pose
            plan_pl_gt.json      fragment id -> 3x3 fractured-to-intact transform
            faces.npz            only with --faces: "k_to_j" -> (M, 2) points of
                                 fragment k that touch fragment j
            preview.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pengwin_reduction.puzzle2d.utils.fracture import fracture_faces, make_puzzle
from pengwin_reduction.puzzle2d.utils.io import make_run_dir, save_puzzle
from pengwin_reduction.puzzle2d.utils.plot import plot_puzzle
from pengwin_reduction.puzzle2d.utils.shapes import random_convex_polygon


def parse_args(argv=None):
    """Parse the level and its options.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments, with the level in ``args.level``.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--n", type=int, default=10, help="number of puzzles")
    common.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[3] / "data",
                        help="parent directory of the run (default: data/ in the repository)")
    common.add_argument("--fragments", type=int, nargs=2, default=[3, 5], metavar=("MIN", "MAX"),
                        help="fragment count range per puzzle")
    common.add_argument("--seed", type=int, help="master seed; random if omitted (saved in run.json)")
    common.add_argument("--max-rotation", type=float, default=12.0, help="largest rotation in degrees")
    common.add_argument("--translation", type=float, nargs=2, default=[4.0, 12.0], metavar=("MIN", "MAX"),
                        help="outward translation range in mm")
    common.add_argument("--faces", action="store_true", help="also save the ground-truth faces to align")
    common.add_argument("--no-preview", action="store_true", help="skip preview.png")

    parser = argparse.ArgumentParser(prog="python -m pengwin_reduction.puzzle2d", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    levels = parser.add_subparsers(dest="level", required=True)
    levels.add_parser("simple", parents=[common], help="convex polygons, straight cuts")
    jagged = levels.add_parser("jagged", parents=[common], help="convex polygons, rough fracture cuts")
    jagged.add_argument("--roughness", type=float, default=1.0, help="size of the small bumps of the cuts, mm rms")
    jagged.add_argument("--bend", type=float, default=2.0, help="size of the slow curve of the cuts, mm rms")
    return parser.parse_args(argv)


def main(argv=None):
    """Generate and save all puzzles of one run.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    pathlib.Path
        The run directory.
    """
    args = parse_args(argv)
    roughness, bend = (0.0, 0.0) if args.level == "simple" else (args.roughness, args.bend)
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**32)
    run_dir = make_run_dir(args.output, args.level)
    puzzles = []
    for i in range(args.n):
        rng = np.random.default_rng([seed, i])
        n_fragments = int(rng.integers(args.fragments[0], args.fragments[1] + 1))
        fragments, plan = make_puzzle(random_convex_polygon(rng), n_fragments, rng, args.max_rotation,
                                      tuple(args.translation), roughness, bend)
        name = f"puzzle_{i:03d}"
        faces = fracture_faces(fragments, plan) if args.faces else None
        save_puzzle(run_dir / name, fragments, plan, faces)
        if not args.no_preview:
            fig = plot_puzzle(fragments, plan, title=f"{args.level} {name}")
            fig.savefig(run_dir / name / "preview.png", dpi=100)
            plt.close(fig)
        puzzles.append({"name": name, "seed": [seed, i], "n_fragments": n_fragments})
        print(f"{name}: {n_fragments} fragments")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = {"level": args.level, "seed": seed, "settings": settings, "puzzles": puzzles}
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"Wrote {args.n} puzzles to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
