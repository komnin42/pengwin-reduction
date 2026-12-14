"""Side-by-side GIF of one puzzle: the fragments being tried on the left, the UCS search tree and queue on the right.

Replays the same loop as ``ucs_2d.ucs`` on the cached ICP fits (no ICP is run).
Usage: ucs_live.py <puzzle.pkl with fragments, plan, cache> <out.gif> ["Puzzle name"]
"""

import heapq
import itertools
import pickle
import sys
import types

sys.modules.setdefault("pandas", types.ModuleType("pandas"))   # only all_orders() needs pandas, and it is not called

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pengwin_reduction.ucs_2d.ucs_2d as U

UCS_C, GREEDY_C, INK, INK2, GREY, HOT = "#257de0", "#f47230", "#191919", "#666666", "#b5b5b5", "#ec4647"

data = pickle.load(open(sys.argv[1], "rb"))
pz = U.Puzzle(data["fragments"], data["plan"], w_collision=5.0)
pz.cache = data["cache"]
L = pz.name                                        # fragment id -> letter
moving_ids = [k for k in pz.fragments if k != pz.anchor]


def label(order):
    return "A" + "".join(" → " + o for o in order)


# ---------------------------------------------------------------------------------------------------------------------
# Replay UCS (same loop as ucs_2d.ucs) and record what happens
# ---------------------------------------------------------------------------------------------------------------------
events = []
frontier = [(0.0, 0, {pz.anchor: np.eye(3)}, ())]
tie, done = itertools.count(1), set()
while frontier:
    g, _, placed, order = heapq.heappop(frontier)
    key = frozenset((j, tuple(np.round(T, 6).ravel())) for j, T in placed.items())
    if key in done:
        continue
    done.add(key)
    events.append(("pop", order, g, dict(placed), sorted((c, o) for c, _, _, o in frontier)))
    if len(placed) == len(pz.fragments):
        break
    for k in pz.fragments:
        if k in placed:
            continue
        best = U.chosen_runs(pz, k, placed)[0]
        new = order + (L[k],)
        heapq.heappush(frontier, (g + best["cost"], next(tie), {**placed, k: best["poses"][-1]}, new))
        events.append(("push", new, g + best["cost"], dict(placed), k, best,
                       sorted((c, o) for c, _, _, o in frontier)))
ucs_order = events[-1][1]
greedy_order, greedy_total = U.run_greedy(pz, verbose=False)
greedy_order = tuple(greedy_order)
TITLE = sys.argv[3] if len(sys.argv) > 3 else "Puzzle"

# greedy's steps, from the cache: cumulative cost per partial order, and the placement of each step
greedy_nodes, greedy_steps, g_placed_now, g_cost = {}, [], {pz.anchor: np.eye(3)}, 0.0
for letter in greedy_order:
    k = pz.id[letter]
    r = U.chosen_runs(pz, k, g_placed_now)[0]
    greedy_steps.append((k, r, dict(g_placed_now)))
    g_cost += r["cost"]
    greedy_nodes[greedy_order[:len(greedy_steps)]] = g_cost
    g_placed_now[k] = r["poses"][-1]

# ---------------------------------------------------------------------------------------------------------------------
# Tree layout: the full tree of orders, so positions never jump; only nodes UCS has generated are drawn
# ---------------------------------------------------------------------------------------------------------------------
letters = sorted(L[k] for k in moving_ids)
leaves = list(itertools.permutations(letters))
pos = {(): (0.0, 0.0)}
for depth in range(1, len(letters) + 1):
    for prefix in {leaf[:depth] for leaf in leaves}:
        xs = [i for i, leaf in enumerate(leaves) if leaf[:depth] == prefix]
        pos[prefix] = (np.mean(xs) - (len(leaves) - 1) / 2, -depth * 1.35)

# axis limits of the puzzle panel: every pose that will be shown
shown = [pz.outline(k) for k in pz.fragments]
for e in events:
    if e[0] == "push":
        k, best = e[4], e[5]
        shown += [pz.outline(k, P) for P in U.move_path(pz, k, best["poses"][-1])]
allpts = np.vstack(shown)
lo, hi = allpts.min(axis=0) - 4, allpts.max(axis=0) + 4

# ---------------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 7.6), dpi=90)
ax_p = fig.add_axes([0.02, 0.05, 0.5, 0.74])
ax_t = fig.add_axes([0.55, 0.30, 0.43, 0.52])
ax_q = fig.add_axes([0.55, 0.03, 0.43, 0.24])


def draw(state):
    """state: dict with placed, moving (id, pose, share), tree (nodes, opened, current), queue, caption, sub, final."""
    for a in (ax_p, ax_t, ax_q):
        a.clear()
        a.axis("off")
    fig.texts.clear()
    fig.text(0.02, 0.95, state["caption"], fontsize=19, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.885, state.get("sub", ""), fontsize=13.5, color=INK2, va="top")

    # --- puzzle ---
    placed, mv = state["placed"], state.get("moving")
    for k in pz.fragments:
        if mv and k == mv[0]:
            continue
        if k in placed:
            P = pz.outline(k, placed[k])
            ax_p.fill(*P.T, color=pz.colour[k], alpha=0.75, ec="k", lw=0.8)
        else:
            P = pz.outline(k)
            ax_p.fill(*P.T, color=pz.colour[k], alpha=0.25, ec="#7a7a7a", lw=1.3, ls="--")
        ax_p.text(*P.mean(axis=0), L[k], ha="center", va="center", fontsize=15, weight="bold",
                  color=INK if k in placed else INK2)
    if mv:
        k, P, share = mv
        out = pz.outline(k, P)
        hot = share > 0.01
        ax_p.fill(*out.T, color=HOT if hot else pz.colour[k], alpha=0.85, ec="k", lw=1.2)
        ax_p.text(*out.mean(axis=0), L[k], ha="center", va="center", fontsize=15, weight="bold", color=INK)
        if hot:
            ax_p.text(1.0, 1.0, f"{L[k]} is {share:.0%} inside another piece", transform=ax_p.transAxes,
                      ha="right", va="bottom", fontsize=13, color=HOT, weight="bold")
    ax_p.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
    ax_p.text(0.0, 1.0, "solid = placed     dashed = still where the fracture left it", transform=ax_p.transAxes,
              fontsize=10.5, color=INK2, va="bottom")

    # --- tree ---
    nodes, opened, current, final = state["nodes"], state["opened"], state.get("current"), state.get("final")
    for o, cost in nodes.items():
        if o == ():
            continue
        (x0, y0), (x1, y1) = pos[o[:-1]], pos[o]
        colour, lw, ls = GREY, 1.6, "-"
        if final and o == ucs_order[:len(o)]:
            colour, lw = UCS_C, 4
        elif final == "greedy" and o == greedy_order[:len(o)]:
            colour, lw, ls = GREEDY_C, 4, (0, (4, 2))
        ax_t.plot([x0, x1], [y0, y1], color=colour, lw=lw, ls=ls, zorder=1)
    if final == "greedy" and greedy_order[:1] == ucs_order[:1]:   # shared first edge: offset the dashed copy
        (x0, y0), (x1, y1) = pos[()], pos[greedy_order[:1]]
        ax_t.plot([x0 + 0.12, x1 + 0.12], [y0, y1], color=GREEDY_C, lw=4, ls=(0, (4, 2)), zorder=1)
    for o, cost in nodes.items():
        x, y = pos[o]
        is_open = o in opened
        face = "#fff3c4" if o == current else ("white" if not is_open else "#eef4fc")
        edge = INK if is_open or o == current else GREY
        ax_t.add_patch(plt.Circle((x, y), 0.36, fc=face, ec=edge, lw=2.6 if o == current else 1.6, zorder=3))
        ax_t.text(x, y, o[-1] if o else "A", ha="center", va="center", fontsize=15, weight="bold",
                  color=INK if is_open or o == current else INK2, zorder=4)
        ax_t.text(x, y - 0.5, f"{cost:.2f}", ha="center", va="top", fontsize=12,
                  color=INK if is_open or o == current else INK2, zorder=4)
        if is_open:
            n = opened.index(o) + 1
            ax_t.add_patch(plt.Circle((x - 0.36, y + 0.3), 0.17, fc=INK, ec="white", lw=1.2, zorder=5))
            ax_t.text(x - 0.36, y + 0.3, str(n), ha="center", va="center", fontsize=9, color="white",
                      weight="bold", zorder=6)
    ax_t.set(xlim=(-3.2, 3.2), ylim=(-len(letters) * 1.35 - 0.8, 0.55), aspect="equal")
    ax_t.text(-3.2, 0.55, "search tree (number in the circle = cost so far)", fontsize=10.5, color=INK2,
              va="bottom")

    # --- queue ---
    queue = state["queue"]
    ax_q.text(0, 1, "queue, cheapest first  (UCS always opens the top one)", fontsize=12, weight="bold", color=INK,
              va="top", transform=ax_q.transAxes)
    for i, (c, o) in enumerate([] if final else queue[:5]):
        top = i == 0
        ax_q.text(0.02, 0.78 - i * 0.17, f"{'▶ ' if top else '   '}{label(o):<18s}", fontsize=12.5,
                  family="DejaVu Sans Mono", color=INK if top else INK2, weight="bold" if top else "normal",
                  va="top", transform=ax_q.transAxes)
        ax_q.text(0.55, 0.78 - i * 0.17, f"{c:.2f}", fontsize=12.5, family="DejaVu Sans Mono",
                  color=INK if top else INK2, weight="bold" if top else "normal", va="top",
                  transform=ax_q.transAxes)
    if final:
        ax_q.texts[-1].remove()
        ax_q.text(0, 1, f"search finished after opening {len(opened)} plans", fontsize=12, weight="bold",
                  color=INK, va="top", transform=ax_q.transAxes)
    elif not queue:
        ax_q.text(0.02, 0.78, "(empty)", fontsize=12.5, color=INK2, va="top", transform=ax_q.transAxes)

    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


# ---------------------------------------------------------------------------------------------------------------------
# The script of the animation
# ---------------------------------------------------------------------------------------------------------------------
frames, durations = [], []


def shot(state, ms):
    frames.append(draw(state))
    durations.append(ms)


nodes, opened, queue = {(): 0.0}, [], [(0.0, ())]
base = dict(placed={pz.anchor: np.eye(3)}, nodes=nodes, opened=opened, queue=queue)
shot(dict(base, nodes=dict(nodes), opened=list(opened), queue=list(queue),
          caption=f"{TITLE}: A stays fixed. In which order should {', '.join(letters[:-1])} and {letters[-1]} go back?",
          sub="Cost of adding a piece = how badly it fits + 5 × how much it collides on its way in"), 3500)

prev_open = None
for e in events:
    if e[0] == "pop":
        _, order, g, placed, q_after = e
        opened.append(order)
        step_back = prev_open is not None and order[:-1] != prev_open
        complete = len(order) == len(letters)
        if complete:
            caption = f"The cheapest plan in the queue is complete: {label(order)}, total {g:.2f}. Done."
            sub = "Nothing left in the queue can end up cheaper, so this is the best order."
        elif step_back:
            caption = f"Step back: open {label(order)} ({g:.2f}) instead"
            child = min((o for o in nodes if o[:-1] == prev_open), key=nodes.get)
            sub = f"Going on from {label(prev_open)} now costs {nodes[child]:.2f}; this plan is cheaper so far."
        else:
            caption = f"Open the cheapest plan in the queue: {label(order)} ({g:.2f})"
            sub = "Try adding each piece that is not placed yet."
        nodes_now = dict(nodes)
        shot(dict(placed=placed, nodes=nodes_now, opened=list(opened), current=order, queue=list(queue),
                  caption=caption, sub=sub), 4500 if (step_back or complete) else 2600)
        queue = q_after
        prev_open = order
        if complete:
            break
    else:
        _, new, total, placed, k, best, q_after = e
        T = best["poses"][-1]
        path = U.move_path(pz, k, T)
        shares = U.collision_along(pz, k, T, placed)
        caption = f"Try {L[k]} next:  {label(new)}"
        for i in list(range(0, len(path), 2)) + ([len(path) - 1] if (len(path) - 1) % 2 else []):
            shot(dict(placed=placed, moving=(k, path[i], shares[i]), nodes=dict(nodes), opened=list(opened),
                      current=new[:-1], queue=list(queue), caption=caption, sub=f"moving {L[k]} into place…"),
                 110)
        if best["collision"] >= 0.1:   # hold on the worst moment of the move, so the collision is seen
            w = int(np.argmax(shares))
            shot(dict(placed=placed, moving=(k, path[w], shares[w]), nodes=dict(nodes), opened=list(opened),
                      current=new[:-1], queue=list(queue), caption=caption,
                      sub=f"on its way in, {L[k]} runs through another piece"), 2200)
        nodes[new] = total
        queue = q_after
        coll = best["collision"]
        sub = (f"fit {best['fit']:.2f} + 5 × collision {coll:.2f} = +{best['cost']:.2f}   →   "
               f"{label(new)} costs {total:.2f}" + ("   (collides!)" if coll >= 0.1 else ""))
        shot(dict(placed=placed, moving=(k, T, 0.0), nodes=dict(nodes),
                  opened=list(opened), current=new[:-1], queue=list(queue), caption=caption, sub=sub), 2600)

final_placed = events[-1][3]
shot(dict(placed=final_placed, nodes=dict(nodes), opened=list(opened), queue=list(queue), final="ucs",
          caption=f"UCS: {label(ucs_order)}, total {events[-1][2]:.2f}",
          sub="Blue = the order UCS found."), 3500)
if greedy_order != ucs_order:
    d = next(i for i, (g, u) in enumerate(zip(greedy_order, ucs_order)) if g != u)
    g_worst = max(greedy_steps, key=lambda st: st[1]["collision"])
    if g_worst[1]["collision"] >= 0.1:   # show the worst moment of greedy's worst move
        k, r, before = g_worst
        shares = U.collision_along(pz, k, r["poses"][-1], before)
        w = int(np.argmax(shares))
        g_left = dict(placed=before, moving=(k, U.move_path(pz, k, r["poses"][-1])[w], shares[w]))
        why = f", and {L[k]} then collides on its way in."
    else:                                # no collision: show greedy's finished assembly
        g_left = dict(placed=dict(g_placed_now))
        why = "; no collision, its pieces just fit worse by the cost."
    shot(dict(g_left, nodes={**nodes, **greedy_nodes}, opened=list(opened), queue=list(queue), final="greedy",
              caption=f"Greedy never steps back: {label(greedy_order)}, total {greedy_total:.2f}",
              sub=f"Orange = at step {d + 1} greedy took {greedy_order[d]} because it was cheaper right then" + why),
         5000)

frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
print(f"{len(frames)} frames, {sum(durations) / 1000:.0f} s -> {sys.argv[2]}")
