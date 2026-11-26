"""How well ICP puts fragments back from their ground-truth fracture faces.

For every moving fragment p and neighbour q, p's face is moved from its
fractured pose onto q's face in q's true pose, and the result is compared
with p's true pose (proposal target: 5 mm mean point distance and 5 degrees).

    python tools/benchmarks/icp_benchmark.py <cases> [--n 30] [--multi-start]

``<cases>`` is a 2D puzzle run made with ``--faces`` or a folder of 3D cases
(simulated output of the 3D generator, or the clinical ``mesh`` folder).
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import find_cases, load_case
from pengwin_reduction.icp import apply_transform, candidate_fits, icp, pose_error


def within(error, mm=5.0, deg=5.0):
    """Check an error against the proposal's target.

    Parameters
    ----------
    error : tuple of float
        ``(mean point distance in mm, rotation in degrees)``.
    mm, deg : float, optional
        Thresholds.

    Returns
    -------
    bool
        True if both are within the thresholds.
    """
    return error[0] <= mm and error[1] <= deg


def main(argv=None):
    """Run the benchmark and print a summary.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    dict
        Share within target for ``"pair"``, ``"joint"`` and, with
        ``--multi-start``, ``"multi_best"`` and ``"multi_top3"``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path, help="2D puzzle run or folder of 3D cases")
    parser.add_argument("--n", type=int, default=30, help="number of cases")
    parser.add_argument("--multi-start", action="store_true",
                        help="also run ICP from 12 (2D) / 24 (3D) start rotations")
    args = parser.parse_args(argv)

    pair, joint, multi_best, multi_top3, seconds = [], [], [], [], 0.0
    for case in find_cases(args.cases)[: args.n]:
        fragments, plan, faces = load_case(case)
        for p, points in fragments.items():
            identity = np.eye(points.shape[1] + 1)
            neighbours = [q for q in fragments if (p, q) in faces and (q, p) in faces]
            if np.allclose(plan[p], identity) or not neighbours:
                continue
            targets = {q: apply_transform(plan[q], faces[q, p]) for q in neighbours}
            for q in neighbours:
                start = time.time()
                pair.append(within(pose_error(icp(faces[p, q], targets[q])[0], plan[p], points)))
                seconds += time.time() - start
                if args.multi_start:
                    errors = [pose_error(T, plan[p], points) for _, T in candidate_fits(faces[p, q], targets[q])]
                    multi_best.append(within(errors[0]))
                    multi_top3.append(any(within(e) for e in errors))
            if len(neighbours) >= 2:
                source = np.vstack([faces[p, q] for q in neighbours])
                target = np.vstack([targets[q] for q in neighbours])
                joint.append(within(pose_error(icp(source, target)[0], plan[p], points)))

    result = {"pair": float(np.mean(pair)), "joint": float(np.mean(joint)) if joint else float("nan")}
    print(f"{len(pair)} face pairs: {result['pair']:.0%} within 5 mm / 5 deg, "
          f"{1000 * seconds / len(pair):.0f} ms per pair")
    print(f"{len(joint)} fragments with >= 2 neighbours, all faces at once: {result['joint']:.0%} within 5 mm / 5 deg")
    if args.multi_start:
        result.update(multi_best=float(np.mean(multi_best)), multi_top3=float(np.mean(multi_top3)))
        print(f"multi-start: best fit {result['multi_best']:.0%}, true pose among top 3 {result['multi_top3']:.0%}")
    return result


if __name__ == "__main__":
    main()
