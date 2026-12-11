"""Reassemble 2D puzzles by fitting each fragment to the fragments already joined, and score every order.

Used by ``notebooks/06_icp_on_joined_fragments.ipynb`` and ``notebooks/07_icp_with_collision_penalty.ipynb``.

Words used throughout:

broken edge
    The part of a fragment's outline that is a fracture line (touches another fragment in the intact pose), as opposed
    to the original outside of the bone. The search knows which points are broken, not which neighbour they touch.
open edge
    The broken edge of the placed fragments that is still waiting for a partner.
fit
    Share of the new fragment's broken edge with nothing to sit against: each point's distance to the open edge,
    capped at 2 mm and divided by 2 mm, averaged. 0 = all of it lines up.
collision
    The fragment is moved from where it lies to its new pose along a straight path. At each of 21 poses, the share of
    its (slightly shrunk) area inside other fragments; the collision is the largest share. 0 = never touches anything.
cost
    ``fit + w_collision * collision`` for one placement; the total of an order is the sum over its placements.

Contents, in order: puzzles and outlines, ICP, the joined piece, the cost, candidates, orders and greedy, picking
puzzles where greedy loses, plots and animations.
"""

import heapq
import itertools
from string import ascii_uppercase

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import shapely.affinity
from IPython.display import HTML
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ..case_generation_2d.fracture_face_builder import contact_labels
from ..case_generation_2d.outline_generator import densify
from ..case_generation_2d.outline_splitter import smooth_noise
from ..case_generation_2d.puzzle_builder import assemble_puzzle, make_puzzle
from ..collision_detection_2d.path_interpolator import straight_path
from ..point_geometry.point_transformer import apply_transform
from ..point_geometry.rigid_transform_builder import rigid_transform, rotation_angle

M = 2.0              # mm: distances are capped at this in the fit
W_COLLISION = 5.0    # default weight of the collision in the cost
SHRINK = 0.5         # mm the moving fragment is shrunk by before measuring collisions
COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]


# ----------------------------------------------------------------------------------------------------------------------
# The puzzle object
# ----------------------------------------------------------------------------------------------------------------------

class Puzzle:
    """A 2D puzzle plus what the search needs: broken edges, names, colours and a cache of fits.

    Parameters
    ----------
    fragments : dict of str to numpy.ndarray
        Fragment id to outline in the fractured pose, shape ``(N, 2)``. Ids must be numeric strings
        (``contact_labels`` needs them).
    plan : dict of str to numpy.ndarray
        Fragment id to fractured-to-intact transform, shape ``(3, 3)``; the anchor has the identity.
    w_collision : float, optional
        Weight of the collision in the cost; 0 makes the cost the fit alone.

    Attributes
    ----------
    anchor : str
        Id of the fragment that stays fixed. It is called "A"; the others get B, C, ... in id order.
    name, id : dict
        Fragment id to letter and back.
    broken : dict of str to numpy.ndarray
        Fragment id to its broken-edge points (fractured pose).
    """

    def __init__(self, fragments, plan, w_collision=W_COLLISION):
        self.fragments, self.plan, self.w_collision = fragments, plan, w_collision
        labels = contact_labels(fragments, plan)
        self.broken = {k: fragments[k][labels[k] > 0] for k in fragments}
        self.anchor = next(k for k in fragments if np.allclose(plan[k], np.eye(3)))
        ids = [self.anchor] + [k for k in fragments if k != self.anchor]
        self.name = {k: ascii_uppercase[i] for i, k in enumerate(ids)}
        self.id = {v: k for k, v in self.name.items()}
        self.colour = {k: COLOURS[i % len(COLOURS)] for i, k in enumerate(ids)}
        self.cache = {}

    def outline(self, k, T=None):
        """Outline of fragment k at pose T (default: fractured pose)."""
        return self.fragments[k] if T is None else apply_transform(T, self.fragments[k])

    def letters(self, order):
        """Fragment ids or letters -> tuple of letters."""
        return tuple(self.name.get(k, k) for k in order)


# ----------------------------------------------------------------------------------------------------------------------
# Puzzles and outlines
# ----------------------------------------------------------------------------------------------------------------------

def jagged_line(start, end, rng, roughness=1.0, bend=2.0, pinned=False):
    """Points every ~1 mm from start to end, shifted sideways by smooth noise as in ``outline_splitter.fracture_cut``.

    ``bend`` is the slow curve (rms mm over ~20 mm), ``roughness`` the small bumps (rms mm over ~5 mm).
    With ``pinned`` the shift is zero at both ends, so corners stay where they are.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    length = np.linalg.norm(d)
    n = int(np.ceil(length)) + 1
    t = np.linspace(0.0, 1.0, n)
    normal = np.array([-d[1], d[0]]) / length
    shift = smooth_noise(rng, n, bend, 20.0) + smooth_noise(rng, n, roughness, 5.0)
    if pinned:
        shift *= np.sin(np.pi * t)
    return start + t[:, None] * d + shift[:, None] * normal


def outline_of(polygon):
    """Counter-clockwise outline of a shapely polygon with a point at least every 1 mm, first point not repeated."""
    return densify(np.asarray(orient(polygon).exterior.coords)[:-1], 1.0)


def above(line, top=60.0):
    """Region above a left-to-right line."""
    return Polygon(np.vstack([line, [[line[-1, 0], top], [line[0, 0], top]]]))


def largest(shape):
    """The largest part of a shape (drops zero-area slivers left where cuts meet the rim)."""
    return max(getattr(shape, "geoms", [shape]), key=lambda g: g.area)


def _small_half_ellipse(rng, left):
    """A small rough half-ellipse carved out of the region `left`, its flat side on the vertical cut."""
    angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    radial = 1 + smooth_noise(rng, 80, 0.06, 5.0)
    ellipse = Polygon(np.column_stack([6.0 * radial * np.cos(angles), 9.0 * radial * np.sin(angles)]))
    return ellipse.intersection(left)


def capped_disk_puzzle(seed=5, radius=40.0):
    """The disk puzzle of notebook 06 (greedy loses on fit alone).

    A: left half plus a cap at the top and bottom of the right side (fixed). B: small half-ellipse carved out of A.
    C, D: bands between the caps. The fragments are pushed far out to the right by hand (they are enclosed by A on
    three sides, so small pushes would overlap).
    """
    rng = np.random.default_rng(seed)
    disk = Point(0, 0).buffer(radius, quad_segs=64)
    left = Polygon(np.vstack([jagged_line((0, -60), (0, 60), rng), [[-60, 60], [-60, -60]]]))
    top_cut = jagged_line((-60, 22), (60, 22), rng)
    mid_cut = jagged_line((-60, 0), (60, 0), rng)
    bottom_cut = jagged_line((-60, -22), (60, -22), rng)
    small = _small_half_ellipse(rng, left)
    right = disk.difference(left)
    upper_band = right.intersection(above(mid_cut)).difference(above(top_cut))
    lower_band = right.difference(above(mid_cut)).intersection(above(bottom_cut))
    a_shape = disk.difference(upper_band).difference(lower_band).difference(small)
    pieces = [outline_of(largest(s)) for s in (a_shape, small, upper_band, lower_band)]
    moves = [np.eye(3),
             rigid_transform(20.0, (95.0, 0.0), pieces[1].mean(axis=0)),
             rigid_transform(-8.0, (48.0, 14.0), pieces[2].mean(axis=0)),
             rigid_transform(8.0, (48.0, -14.0), pieces[3].mean(axis=0))]
    return assemble_puzzle(pieces, moves)


def displace_outward(pieces, rng, attempts=3000):
    """Intact-to-fractured transforms like the generator's: turn up to 12 deg, push 4-12 mm outward, no overlaps.

    pieces[0] stays fixed. Outward is away from the origin, except for pieces[1], which is pushed to the right
    (in the quartered disk it sits in a pocket of the anchor that opens to the right).
    """
    polygons = [Polygon(p) for p in pieces]
    transforms, moved = [np.eye(3)], [polygons[0]]
    for i in range(1, len(pieces)):
        out = np.array([1.0, 0.0]) if i == 1 else np.array(polygons[i].centroid.coords[0])
        out /= np.linalg.norm(out)
        side = np.array([-out[1], out[0]])
        for _ in range(attempts):
            T = rigid_transform(rng.uniform(-12, 12), rng.uniform(4, 12) * out + rng.uniform(-2, 2) * side,
                                pieces[i].mean(axis=0))
            candidate = Polygon(apply_transform(T, pieces[i]))
            if all(candidate.intersection(m).area < 1e-6 for m in moved):
                break
        else:
            raise RuntimeError("no displacement without overlap")
        transforms.append(T)
        moved.append(candidate)
    return transforms


def quartered_disk_puzzle(seed=5, radius=40.0):
    """The disk puzzle of notebook 07 (collision penalty).

    A: left half (fixed). B: small half-ellipse carved out of A. C, D: upper and lower right quarters. Displaced with
    :func:`displace_outward` (seeded with `seed`), so the fragments stay crowded around the fracture.
    """
    rng = np.random.default_rng(seed)
    disk = Point(0, 0).buffer(radius, quad_segs=64)
    left = Polygon(np.vstack([jagged_line((0, -60), (0, 60), rng), [[-60, 60], [-60, -60]]]))
    mid_cut = jagged_line((-60, 0), (60, 0), rng)
    small = _small_half_ellipse(rng, left)
    right = disk.difference(left)
    shapes = (disk.intersection(left).difference(small), small,
              right.intersection(above(mid_cut)), right.difference(above(mid_cut)))
    pieces = [outline_of(largest(s)) for s in shapes]
    return assemble_puzzle(pieces, displace_outward(pieces, np.random.default_rng(seed)))


def bone_outline(length=120.0, shaft=22.0, head=20.0):
    """A simple long-bone silhouette (mm): a shaft with a two-lobed end and a round end."""
    shape = unary_union([box(-length / 2, -shaft / 2, length / 2, shaft / 2),
                         Point(-length / 2, 6).buffer(head), Point(-length / 2, -8).buffer(0.8 * head),
                         Point(length / 2, 0).buffer(0.9 * head)])
    return outline_of(shape.simplify(0.3))


def outline_from_mask(mask, pixel_mm=1.0):
    """Outline (mm) of the largest region of a 2D binary mask, a point at least every 1 mm."""
    from skimage import measure
    contour = max(measure.find_contours(mask.astype(float), 0.5), key=len)[:, ::-1] * pixel_mm
    return outline_of(Polygon(contour).simplify(0.3))


# ----------------------------------------------------------------------------------------------------------------------
# ICP
# ----------------------------------------------------------------------------------------------------------------------

def kabsch(source, target):
    """Rigid transform (3x3) that best moves source points onto paired target points."""
    s, t = source.mean(axis=0), target.mean(axis=0)
    U, _, Vt = np.linalg.svd((source - s).T @ (target - t))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = R, t - R @ s
    return T


def resample(points, step=0.2, max_gap=1.5):
    """Add points every `step` mm between consecutive points that are less than `max_gap` mm apart."""
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        length = np.linalg.norm(b - a)
        if length < max_gap:
            n = max(int(np.ceil(length / step)), 1)
            out.append(a + np.arange(1, n + 1)[:, None] / n * (b - a))
        else:
            out.append(b[None])
    return np.vstack(out)


def icp_trimmed(source, target, start, iterations=150, far=6.0, near=0.5, tol=1e-6, tree=None):
    """Point-to-point ICP using only matches closer than a cutoff that shrinks from `far` to `near` mm.

    Only part of the new fragment's broken edge has a partner, so far-away points must not pull. Returns every pose,
    start first.
    """
    tree = tree or cKDTree(target)
    T, poses = start, [start]
    for i in range(iterations):
        moved = apply_transform(T, source)
        d, idx = tree.query(moved)
        cutoff = max(near, far * 0.85 ** i)
        keep = d < cutoff
        if keep.sum() < 3:
            break
        step = kabsch(moved[keep], target[idx[keep]])
        T = step @ T
        poses.append(T)
        if cutoff == near and np.abs(step - np.eye(3)).max() < tol:
            break
    return poses


def spread(points, spacing):
    """A subset of the points, at least `spacing` mm apart."""
    keep = [points[0]]
    for p in points[1:]:
        if min(np.linalg.norm(p - q) for q in keep) >= spacing:
            keep.append(p)
    return np.array(keep)


# ----------------------------------------------------------------------------------------------------------------------
# The joined piece
# ----------------------------------------------------------------------------------------------------------------------

def joined_outline(pz, poses):
    """Union of the placed fragments: (raw union, union with hairline seams closed by growing and shrinking 0.5 mm)."""
    union = unary_union([Polygon(pz.outline(k, T)) for k, T in poses.items()])
    return union, union.buffer(0.5, join_style="mitre").buffer(-0.5, join_style="mitre")


def open_edge(pz, placed, tol=1.0):
    """Broken-edge points of the placed fragments that lie on the joined outline (resampled every 0.2 mm)."""
    _, closed = joined_outline(pz, placed)
    points = np.vstack([resample(apply_transform(T, pz.broken[k])) for k, T in placed.items()])
    return points[shapely.distance(closed.boundary, shapely.points(points)) < tol]


# ----------------------------------------------------------------------------------------------------------------------
# The cost
# ----------------------------------------------------------------------------------------------------------------------

def placement_error(pz, k, T):
    """Mean point distance (mm) and rotation error (deg) of fragment k at pose T against the ground truth."""
    distance = np.linalg.norm(pz.outline(k, T) - pz.outline(k, pz.plan[k]), axis=1).mean()
    angle = abs((rotation_angle(T) - rotation_angle(pz.plan[k]) + 180) % 360 - 180)
    return distance, angle


def edge_fit(pz, k, T, tree, m=M):
    """Fit of fragment k at pose T against a KD-tree of the open edge."""
    return np.minimum(tree.query(apply_transform(T, resample(pz.broken[k])))[0], m).mean() / m


def obstacles(pz, k, placed):
    """Every fragment but k where it is right now: placed ones at their placed pose, the rest at the fractured pose."""
    return unary_union([Polygon(pz.outline(j, placed.get(j))) for j in pz.fragments if j != k])


def move_path(pz, k, T):
    """Poses of fragment k moving from its fractured position to pose T (straight path, 21 poses)."""
    return straight_path(T, pz.fragments[k].mean(axis=0), steps=20)


def collision_along(pz, k, T, placed, shrink=SHRINK):
    """Share of k's area (shrunk by `shrink` mm) inside other fragments at each pose of its move to T."""
    others = obstacles(pz, k, placed)
    core = Polygon(pz.fragments[k]).buffer(-shrink)
    return np.array([shapely.affinity.affine_transform(core, [*P[0, :2], *P[1, :2], *P[:2, 2]]).intersection(others).area
                     for P in move_path(pz, k, T)]) / core.area


def cost_of(pz, k, T, placed):
    """(cost, fit, collision) of placing fragment k at pose T next to the placed fragments."""
    fit = edge_fit(pz, k, T, cKDTree(open_edge(pz, placed)))
    collision = float(collision_along(pz, k, T, placed).max())
    return fit + pz.w_collision * collision, fit, collision


# ----------------------------------------------------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------------------------------------------------

def candidates(pz, k, placed, spacing=10.0, refine=20):
    """Fit fragment k to the placed fragments from many ICP starts.

    Starts: a point of k's broken edge every `spacing` mm put on a point of the open edge every `spacing` mm, turned
    every 30 deg. Each start gets 15 quick iterations; the `refine` starts with the best fit run to the end and get
    the full cost. Runs ending < 0.5 mm apart are merged (``count`` = how many ended there).

    Returns
    -------
    list of dict
        Distinct end positions, cheapest first; keys poses, cost, fit, collision, mm, deg, count.
    """
    source, target = pz.broken[k], open_edge(pz, placed)
    tree = cKDTree(target)
    quick = []
    for s in spread(source, spacing):
        for t in spread(target, spacing):
            for angle in range(0, 360, 30):
                poses = icp_trimmed(source, target, rigid_transform(angle, t - s, s), iterations=15, tree=tree)
                quick.append((edge_fit(pz, k, poses[-1], tree), poses))
    quick.sort(key=lambda q: q[0])
    runs = []
    for _, first in quick[:refine]:
        poses = first + icp_trimmed(source, target, first[-1], far=2.0, tree=tree)[1:]
        cost, fit, collision = cost_of(pz, k, poses[-1], placed)
        mm, deg = placement_error(pz, k, poses[-1])
        runs.append(dict(poses=poses, cost=cost, fit=fit, collision=collision, mm=mm, deg=deg, count=1))
    distinct = []
    for r in sorted(runs, key=lambda r: r["cost"]):
        here = pz.outline(k, r["poses"][-1])
        same = [d for d in distinct if np.linalg.norm(here - pz.outline(k, d["poses"][-1]), axis=1).mean() < 0.5]
        if same:
            same[0]["count"] += 1
        else:
            distinct.append(r)
    return distinct


def chosen_runs(pz, k, placed):
    """:func:`candidates`, computed once per fragment and placed poses (cached in ``pz.cache``)."""
    key = (k, frozenset((j, tuple(np.round(T, 6).ravel())) for j, T in placed.items()))
    if key not in pz.cache:
        pz.cache[key] = candidates(pz, k, placed)
    return pz.cache[key]


def print_candidates(pz, k, runs, placed, show=6):
    """Table of the cheapest distinct candidates, plus the numbers of the true position (never seen by the search)."""
    true_cost, true_fit, true_collision = cost_of(pz, k, pz.plan[k], placed)
    with_collision = bool(pz.w_collision)                  # the collision column only when it counts in the cost
    print(f"{pz.name[k]} onto {' + '.join(pz.name[j] for j in placed)}   (true position: fit {true_fit:.3f}, "
          + (f"collision {true_collision:.3f}, " if with_collision else "") + f"cost {true_cost:.3f})")
    print(f"{'':3s} {'fit':>6s}" + (f" {'collision':>10s}" if with_collision else "")
          + f" {'cost':>7s} {'runs':>5s} {'mm off':>7s} {'deg off':>8s}")
    for i, r in enumerate(runs[:show], 1):
        print(f"{i:3d} {r['fit']:6.3f}" + (f" {r['collision']:10.3f}" if with_collision else "")
              + f" {r['cost']:7.3f} {r['count']:5d} {r['mm']:7.2f} {r['deg']:8.2f}" + ("   <- chosen" if i == 1 else ""))
    print()


# ----------------------------------------------------------------------------------------------------------------------
# Orders and greedy
# ----------------------------------------------------------------------------------------------------------------------

def all_orders(pz):
    """Place the fragments in every order (anchor first), each time keeping the cheapest candidate.

    Returns
    -------
    results : dict
        Order as letters, e.g. ('D', 'C', 'B') -> list of (fragment id, candidate runs, poses placed before).
    summary : pandas.DataFrame
        One row per order, cheapest first; per step: fragment, fit, collision (if weighted), cost, mm off.
    """
    moving = [k for k in pz.fragments if k != pz.anchor]
    results = {}
    for order in itertools.permutations(moving):
        placed, record = {pz.anchor: np.eye(3)}, []
        for k in order:
            runs = chosen_runs(pz, k, placed)
            record.append((k, runs, dict(placed)))
            placed[k] = runs[0]["poses"][-1]
        results[pz.letters(order)] = record
    rows = []
    for order, record in results.items():
        chosen = [runs[0] for _, runs, _ in record]
        row = {("", "order"): order, ("", "total"): sum(r["cost"] for r in chosen)}
        for i, ((k, _, _), r) in enumerate(zip(record, chosen), 1):
            row[(f"step {i}", "fragment")] = pz.name[k]
            row[(f"step {i}", "fit")] = r["fit"]
            if pz.w_collision:
                row[(f"step {i}", "collision")] = r["collision"]
            row[(f"step {i}", "cost")] = r["cost"]
            row[(f"step {i}", "mm off")] = r["mm"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.columns = pd.MultiIndex.from_tuples(summary.columns)
    return results, summary.sort_values(("", "total")).reset_index(drop=True)


def best_order(summary):
    """(order, total) of the cheapest row of a summary table."""
    row = summary.iloc[0]
    return row[("", "order")], row[("", "total")]


def ucs(pz, verbose=True):
    """Uniform-cost search over placement orders, printing every step it takes."""
    def key(placed):                                   # a partial assembly = which fragments are placed, and where
        return frozenset((j, tuple(np.round(T, 6).ravel())) for j, T in placed.items())

    def name(order):
        return "A" + "".join(" → " + n for n in order)

    start = {pz.anchor: np.eye(3)}
    frontier = [(0.0, 0, start, ())]                   # the priority queue: (cost so far, tie-breaker, placed, order)
    tie, done, popped = itertools.count(1), set(), 0

    while frontier:
        g, _, placed, order = heapq.heappop(frontier)  # take out the cheapest partial assembly
        if key(placed) in done:
            if verbose:
                print(f"  skip {name(order)} ({g:.2f}): already expanded\n")
            continue
        done.add(key(placed))
        popped += 1
        if verbose:
            print(f"pop {popped}: {name(order)}   cost so far {g:.2f}")

        if len(placed) == len(pz.fragments):           # complete and the cheapest thing left: done
            if verbose:
                print(f"  complete, and everything still in the queue costs at least {g:.2f} -> stop")
            return order, g, popped

        for k in pz.fragments:                         # try adding every fragment not placed yet
            if k in placed:
                continue
            best = chosen_runs(pz, k, placed)[0]       # its cheapest ICP fit next to what is placed
            new_cost = g + best["cost"]
            heapq.heappush(frontier, (new_cost, next(tie), {**placed, k: best["poses"][-1]}, order + (pz.name[k],)))
            if verbose:
                parts = f"fit {best['fit']:.2f}" + (f" + {pz.w_collision:g} × collision {best['collision']:.2f}"
                                                    if pz.w_collision else "")
                print(f"  push {name(order + (pz.name[k],)):16s} step cost {best['cost']:.2f} ({parts}) "
                      f"-> total {new_cost:.2f}   ({best['mm']:.1f} mm from true)")

        if verbose:
            queue = sorted(frontier)[:6]
            print("  queue now (cheapest first): "
                  + ", ".join(f"{name(o)} {c:.2f}" for c, _, _, o in queue)
                  + (" ..." if len(frontier) > 6 else "") + "\n")
    return None, float("inf"), popped


def run_greedy(pz, verbose=True):
    """Greedy: always add the fragment whose placement is cheapest right now, never go back. Returns (order, total)."""
    placed, order, total = {pz.anchor: np.eye(3)}, [], 0.0
    while len(placed) < len(pz.fragments):
        options = {k: chosen_runs(pz, k, placed)[0] for k in pz.fragments if k not in placed}
        if verbose:
            print("  from " + " + ".join(pz.name[j] for j in placed) + ": "
                  + ", ".join(f"{pz.name[k]} {r['cost']:.2f}" for k, r in options.items()))
        k = min(options, key=lambda j: options[j]["cost"])
        order.append(pz.name[k])
        total += options[k]["cost"]
        placed[k] = options[k]["poses"][-1]
    if verbose:
        print(f"greedy picks A → {' → '.join(order)}, total {total:.2f}")
    return tuple(order), total


# ----------------------------------------------------------------------------------------------------------------------
# Picking puzzles where greedy loses
# ----------------------------------------------------------------------------------------------------------------------

def expected_costs(fragments, plan):
    """Expected (greedy total, greedy order, best total, best order) if every fit lands in the right place.

    Placing fragment k then costs the share of k's broken edge touching fragments not placed yet, which comes straight
    from the contact labels: every order of every puzzle is scored in milliseconds, without ICP.
    """
    labels = contact_labels(fragments, plan)
    anchor = next(k for k in fragments if np.allclose(plan[k], np.eye(3)))
    share = {}
    for k, l in labels.items():
        b = l[l > 0]
        for j in fragments:
            share[k, j] = float(np.mean(b == int(j))) if len(b) else 0.0
    moving = [k for k in fragments if k != anchor]

    def step(k, placed):
        return sum(share[k, j] for j in moving if j != k and j not in placed)

    def total(order):
        placed, t = {anchor}, 0.0
        for k in order:
            t += step(k, placed)
            placed.add(k)
        return t

    totals = {o: total(o) for o in itertools.permutations(moving)}
    best = min(totals, key=totals.get)
    placed, greedy = {anchor}, []
    while len(placed) < len(fragments):
        k = min((k for k in moving if k not in placed), key=lambda k: step(k, placed))
        greedy.append(k)
        placed.add(k)
    return totals[tuple(greedy)], tuple(greedy), totals[best], best


def ucs_puzzles(outline, n_fragments=4, n_tries=100, margin=0.1, seed=0, roughness=1.0, bend=2.0, verbose=True):
    """Cut `outline` with `n_tries` seeds; keep puzzles where greedy is expected to lose by at least `margin`.

    The expectation assumes every fit is right; check kept puzzles with the real pipeline.

    Returns
    -------
    list of dict
        seed, fragments, plan, expected greedy and best totals; largest gap first.
    """
    kept = []
    for i in range(n_tries):
        rng = np.random.default_rng([seed, i])
        try:
            frags, gt = make_puzzle(outline, n_fragments, rng, roughness=roughness, bend=bend)
        except RuntimeError:
            continue
        g, _, b, _ = expected_costs(frags, gt)
        if g - b >= margin:
            kept.append(dict(seed=[seed, i], fragments=frags, plan=gt, greedy=g, best=b))
    if verbose:
        print(f"kept {len(kept)} of {n_tries} puzzles")
    return sorted(kept, key=lambda p: p["best"] - p["greedy"])

def expected_costs_with_collision(fragments, plan, w_collision=W_COLLISION):
    """Expected (greedy total, greedy order, best total, best order) if every fragment lands at its true position.

    Placing fragment k costs the share of its broken edge touching fragments not placed yet, plus `w_collision` times
    the collision of its straight move to its true position (placed fragments at their true positions, the rest where
    the fracture left them). No ICP, so it is quick; check kept puzzles with the real pipeline.
    """
    pz = Puzzle(fragments, plan, w_collision=w_collision)
    labels = contact_labels(fragments, plan)
    share = {(k, j): float(np.mean(labels[k][labels[k] > 0] == int(j))) for k in fragments for j in fragments}
    moving = [k for k in fragments if k != pz.anchor]
    memo = {}

    def step(k, placed):
        key = (k, frozenset(placed))
        if key not in memo:
            unmatched = sum(share[k, j] for j in moving if j != k and j not in placed)
            collision = float(collision_along(pz, k, plan[k], {j: plan[j] for j in placed}).max())
            memo[key] = unmatched + w_collision * collision
        return memo[key]

    def total(order):
        placed, t = {pz.anchor}, 0.0
        for k in order:
            t += step(k, placed)
            placed.add(k)
        return t

    totals = {o: total(o) for o in itertools.permutations(moving)}
    best = min(totals, key=totals.get)
    placed, greedy = {pz.anchor}, []
    while len(placed) < len(fragments):
        k = min((k for k in moving if k not in placed), key=lambda k: step(k, placed))
        greedy.append(k)
        placed.add(k)
    return totals[tuple(greedy)], tuple(greedy), totals[best], best


def ucs_puzzles_with_collision(outline, n_fragments=4, n_tries=100, margin=0.1, seed=0, w_collision=W_COLLISION,
                               verbose=True):
    """Like :func:`ucs_puzzles`, but the quick estimate includes collisions."""
    kept = []
    for i in range(n_tries):
        rng = np.random.default_rng([seed, i])
        try:
            frags, gt = make_puzzle(outline, n_fragments, rng)
        except RuntimeError:
            continue
        g, _, b, _ = expected_costs_with_collision(frags, gt, w_collision)
        if g - b >= margin:
            kept.append(dict(seed=[seed, i], fragments=frags, plan=gt, greedy=g, best=b))
    if verbose:
        print(f"kept {len(kept)} of {n_tries} puzzles")
    return sorted(kept, key=lambda p: p["best"] - p["greedy"])


# ----------------------------------------------------------------------------------------------------------------------
# Plots and animations
# ----------------------------------------------------------------------------------------------------------------------

def plot_broken_edges(pz):
    """Fractured and intact pose side by side, broken edges as dots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    for ax, intact, title in zip(axes, [False, True], ["fractured: what the search gets", "intact (for reference)"]):
        for k in pz.fragments:
            T = pz.plan[k] if intact else np.eye(3)
            ax.fill(*pz.outline(k, T).T, color=pz.colour[k], alpha=0.35, ec="k", lw=0.5)
            ax.plot(*apply_transform(T, pz.broken[k]).T, ".", ms=2, color=pz.colour[k])
            ax.text(*pz.outline(k, T).mean(axis=0), pz.name[k], weight="bold")
        ax.set(aspect="equal", title=title, xlabel="mm")
    plt.show()


def plot_open_edge(pz, placed):
    """Joined outline of the placed fragments, the open edge, and the broken edge that dropped out."""
    _, closed = joined_outline(pz, placed)
    inner = np.vstack([resample(apply_transform(T, pz.broken[k])) for k, T in placed.items()])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(*closed.exterior.xy, "k", lw=1, label="joined outline")
    ax.plot(*inner.T, ".", color="0.8", ms=2, label="broken edge inside the union (dropped)")
    ax.plot(*open_edge(pz, placed).T, ".", color="#336699", ms=2, label="open edge")
    ax.set(aspect="equal", title="open edge of " + " + ".join(pz.name[k] for k in placed), xlabel="mm")
    ax.legend(fontsize=8, loc="upper left")
    plt.show()


def _player(fig, update, n_frames, interval, save, fps):
    """Build the animation; optionally save it (.gif, or .mp4 with ffmpeg); return the notebook player."""
    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval)
    if save:
        anim.save(save, fps=fps)
    return HTML(anim.to_jshtml())


def animate_icp(pz, moving, poses, source, target, fixed, title, save=None, fps=3):
    """Animate one ICP run (at most 30 ICP frames).

    moving : id of the fragment ICP moves; poses : its poses from ICP (fractured pose shown first);
    source : its broken edge (fractured pose); target : the open edge; fixed : {id: pose} of placed fragments.
    Grey lines are matches closer than 2 mm. `save` = file name (.gif or .mp4).
    """
    shown = np.unique(np.linspace(0, len(poses) - 1, min(len(poses), 30)).astype(int))
    frames = [np.eye(3)] + [poses[i] for i in shown] + [poses[-1]] * 4
    labels = ["fractured position"] + ["start" if i == 0 else f"iteration {i}" for i in shown] + ["converged"] * 4
    tree = cKDTree(target)

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=72)
    for k, T in fixed.items():
        ax.fill(*pz.outline(k, T).T, color=pz.colour[k], alpha=0.35, ec="k", lw=0.5)
        ax.text(*pz.outline(k, T).mean(axis=0), pz.name[k], ha="center", weight="bold")
    ax.plot(*pz.outline(moving, pz.plan[moving]).T, "k--", lw=0.8, label="true position")
    body = ax.fill(*pz.fragments[moving].T, color=pz.colour[moving], alpha=0.5, ec="k", lw=0.8)[0]
    ax.plot(*target.T, ".", color="#336699", ms=2, label="open edge")
    src_line, = ax.plot([], [], "o", color="red", ms=2.5, label=f"{pz.name[moving]}'s broken edge")
    links = LineCollection([], colors="grey", linewidths=0.5)
    ax.add_collection(links)
    caption = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top")
    everything = np.vstack([pz.fragments[moving], pz.outline(moving, poses[0]), target]
                           + [pz.outline(k, T) for k, T in fixed.items()])
    lo, hi = everything.min(axis=0) - 5, everything.max(axis=0) + 5
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1] + 12), aspect="equal", title=title, xlabel="mm")
    ax.legend(loc="lower right", fontsize=8)
    plt.close(fig)

    def update(i):
        pts = apply_transform(frames[i], source)
        body.set_xy(apply_transform(frames[i], pz.fragments[moving]))
        d, idx = tree.query(pts)
        close = d < 2.0
        src_line.set_data(*pts.T)
        links.set_segments(np.stack([pts[close], target[idx[close]]], axis=1))
        caption.set_text(f"{labels[i]}   {close.mean():.0%} of the broken edge within 2 mm")
        return body, src_line, links, caption

    return _player(fig, update, len(frames), 450, save, fps)


def animate_step(pz, results, order, step, save=None):
    """ICP animation of one step (0, 1, ...) of an order from :func:`all_orders`."""
    k, runs, before = results[pz.letters(order)][step]
    return animate_icp(pz, k, runs[0]["poses"], pz.broken[k], open_edge(pz, before), before,
                       f"{pz.name[k]} onto {' + '.join(pz.name[j] for j in before)}", save=save)


def show_order(pz, results, order):
    """One panel per step: the fragment just placed (fit, collision, cost, mm off), the placed fragments, the
    fragments not placed yet as grey outlines where the fracture left them, and the true position dashed."""
    order = pz.letters(order)
    record = results[order]
    fig, axes = plt.subplots(1, len(record), figsize=(4.4 * len(record), 4.6))
    for ax, (k, runs, before) in zip(np.atleast_1d(axes), record):
        chosen = runs[0]
        for j in pz.fragments:
            if j in before:
                ax.fill(*pz.outline(j, before[j]).T, color=pz.colour[j], alpha=0.35, ec="k", lw=0.4)
            elif j != k:
                ax.plot(*np.vstack([pz.fragments[j], pz.fragments[j][:1]]).T, color="0.6", lw=0.8)
        placed_k = pz.outline(k, chosen["poses"][-1])
        ax.fill(*placed_k.T, color=pz.colour[k], alpha=0.8, ec="k", lw=0.8)
        ax.text(*placed_k.mean(axis=0), pz.name[k], ha="center", weight="bold")
        ax.plot(*pz.outline(k, pz.plan[k]).T, "k--", lw=0.8)
        cost_text = (f"fit {chosen['fit']:.2f} + {pz.w_collision:g} × collision {chosen['collision']:.2f} = "
                     f"{chosen['cost']:.2f}" if pz.w_collision else f"cost {chosen['cost']:.2f}")
        ax.set(aspect="equal", xticks=[], yticks=[],
               title=f"{pz.name[k]} onto {' + '.join(pz.name[j] for j in before)}\n{cost_text}\n"
                     f"{chosen['mm']:.1f} mm off")
    total = sum(r[0]["cost"] for _, r, _ in record)
    fig.suptitle(f"A → {' → '.join(order)}   total {total:.2f}   (grey = not placed yet, dashed = true position)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    plt.show()


def animate_order(pz, results, order, save=None, fps=8):
    """Animate the moves of an order; the moving fragment is red while more than 1 % of it is inside another fragment.
    `save` = file name (.gif, or .mp4 with ffmpeg)."""
    order = pz.letters(order)
    frames = []                                # (pose of every fragment, moving fragment, share inside others, caption)
    poses_now = {k: np.eye(3) for k in pz.fragments}
    for k, runs, before in results[order]:
        T = runs[0]["poses"][-1]
        for P, share in zip(move_path(pz, k, T), collision_along(pz, k, T, before)):
            frames.append((dict(poses_now, **{k: P}), k, share, f"moving {pz.name[k]}: {share:.0%} inside other fragments"))
        poses_now[k] = T
    frames += [(dict(poses_now), None, 0.0, "done")] * 6
    everything = np.vstack([pz.outline(j, P) for f in frames for j, P in f[0].items()])
    lo, hi = everything.min(axis=0) - 3, everything.max(axis=0) + 3

    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=72)
    patches = {k: ax.fill(*pz.fragments[k].T, color=pz.colour[k], alpha=0.5, ec="k", lw=0.6)[0] for k in pz.fragments}
    texts = {k: ax.text(0, 0, pz.name[k], ha="center", weight="bold") for k in pz.fragments}
    caption = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top")
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1] + 8), aspect="equal", xlabel="mm", title=f"A → {' → '.join(order)}")
    plt.close(fig)

    def update(i):
        poses, moving, share, text = frames[i]
        for k, P in poses.items():
            outline = pz.outline(k, P)
            patches[k].set_xy(outline)
            texts[k].set_position(outline.mean(axis=0))
            patches[k].set_facecolor("red" if k == moving and share > 0.01 else pz.colour[k])
        caption.set_text(text)
        return [*patches.values(), *texts.values(), caption]

    return _player(fig, update, len(frames), 120, save, fps)
