# Putting Broken Pelvises Back Together with Search

Intro to AI semester project (University of Bern). Team: Daksahaini Chellappah, Teodor Kalinov, Sheryl Lin, Severin Vroomen.

We extend PENGWIN 2026 Task 3 (fracture reduction planning). Task 3 asks *where* each bone fragment goes. We also plan *in which order* the fragments can be moved back without one passing through another, using A* search. ICP proposes candidate positions; the search picks positions and order.

## Setup

```bash
conda env create -f environment.yml
conda activate pengwin
```

Download the PENGWIN 2026 Task 3 data into `data/` (see [`data/README.md`](data/README.md)). The data is not part of this repo.

## Tools

| Script | What it does | Run |
|---|---|---|
| `tools/view_pengwin.py` | Shows one case before and after applying the ground-truth plan (PNG, or interactive with `--open3d`) | `python tools/view_pengwin.py <case>/peripelvic-fracture-fragments.obj <case>/plan_pl_gt.json --open3d` |
| `tools/pengwin_dataset_stats.py` | Per case and fragment: how many fragments move, and by how much (rotation, mm). Writes CSVs and histograms | `python tools/pengwin_dataset_stats.py clinical=data/PENGWIN26_task3_clinical_fractures_train/mesh` |
| `tools/order_matters.py` | Moves every fragment along a straight path to its ground-truth position, tries every order and counts collisions (both directions). Shows whether the order matters and where "largest first" gets stuck | `python tools/order_matters.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 170` |
| `tools/gt_fit_check.py` | Gaps and overlaps between touching fragments in the ground-truth reduction (the basis for the 2 mm collision allowance) | `python tools/gt_fit_check.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 20` |

## Plan

1. 2D puzzles to build and debug the pipeline.
2. Must have: A* plans a collision-free reduction order on simulated PENGWIN cases with known final positions, compared with "largest first", "smallest first", random and greedy.
3. Should have: ICP + search find the final positions, then the order is planned.
4. If time allows: the same on clinical cases.
