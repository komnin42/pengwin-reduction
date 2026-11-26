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
| `tools/clinic_dataset_analysis/clinical_case_visualizer.py` | Shows one case before and after applying the ground-truth plan (PNG, or interactive with `--open3d`) | `python tools/clinic_dataset_analysis/clinical_case_visualizer.py <case>/peripelvic-fracture-fragments.obj <case>/plan_pl_gt.json --open3d` |
| `tools/clinic_dataset_analysis/pengwin_dataset_stats.py` | Per case and fragment: how many fragments move, and by how much (rotation, mm). Writes CSVs and histograms | `python tools/clinic_dataset_analysis/pengwin_dataset_stats.py clinical=data/PENGWIN26_task3_clinical_fractures_train/mesh` |
| `tools/clinic_dataset_analysis/order_matters.py` | Moves every fragment along a straight path to its ground-truth position, tries every order and counts collisions (both directions). Shows whether the order matters and where "largest first" gets stuck | `python tools/clinic_dataset_analysis/order_matters.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 170` |
| `tools/clinic_dataset_analysis/gt_fit_check.py` | Gaps and overlaps between touching fragments in the ground-truth reduction (the basis for the 2 mm collision allowance) | `python tools/clinic_dataset_analysis/gt_fit_check.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 20` |
| `tools/3d_synthetic_data/generate_synthetic_fracture.py` | Splits one NIfTI mask, or every template below a directory, into 3–5 connected fragments and exports exact ground truth | `python tools/3d_synthetic_data/generate_synthetic_fracture.py <file-or-directory> --seed 42` |
| `python -m pengwin_reduction.puzzle2d <level>` | Generates 2D puzzles at two levels: `simple` (convex polygons, straight cuts) and `jagged` (convex polygons, rough fracture cuts shaped like PENGWIN's simulated fracture surfaces; the proposal's dataset with `--n 50 --fragments 3 4`). `--faces` also saves the faces to align | `python -m pengwin_reduction.puzzle2d jagged --n 50 --fragments 3 4 --faces` |
| `tools/2d_synthetic_puzzles/view_2d_puzzle.py` | Shows one 2D puzzle, fractured and reduced | `python tools/2d_synthetic_puzzles/view_2d_puzzle.py data/2D_puzzles_<id>/puzzle_000` |
| `tools/2d_synthetic_puzzles/order_check_2d.py` | 2D version of `order_matters.py`: counts collision-free reduction orders per puzzle | `python tools/2d_synthetic_puzzles/order_check_2d.py data/2D_puzzles_<id>` |
| `tools/benchmarks/icp_benchmark.py` | Puts fragments back with ICP from their ground-truth fracture faces and scores them against the 5 mm / 5° target (one face pair, all neighbours at once, optional multi-start) | `python tools/benchmarks/icp_benchmark.py results/synthetic_batch --n 30` |
| `tools/benchmarks/search_benchmark.py` | Finds a collision-free reduction order with uniform-cost search and compares it with brute force, largest first, smallest first, greedy and random | `python tools/benchmarks/search_benchmark.py results/synthetic_batch --n 30` |

## 2D puzzles

Run `python -m pengwin_reduction.puzzle2d simple|jagged` (`--help` for the
options; needs the package installed, see Setup). The entry point is
`src/pengwin_reduction/puzzle2d/__main__.py`; the helpers it uses are in
`puzzle2d/utils/`. Each run goes to `data/2D_puzzles_<level>_yy_mm_dd_hh_mm_ss/` (`--output` to
change); `run.json` stores the level, settings and the seed of every puzzle.
Without `--seed` a random seed is drawn and saved.

Each puzzle directory holds `fragments.npz` (fragment id → `(N, 2)` outline in
the fractured pose, in mm) and `plan_pl_gt.json` (fragment id → `3x3`
fractured-to-intact transform), the 2D counterpart of the `(N, 3)` vertices and
`4x4` matrices of the 3D cases. With `--faces`, `faces.npz` adds the
ground-truth faces to align: key `"k_to_j"` → `(M, 2)` points of fragment `k`
that touch fragment `j` when reduced. Aligning `"k_to_j"` with `"j_to_k"` puts
the two fragments together. Load a puzzle with
`fragments, plan, faces = pengwin_reduction.puzzle2d.utils.io.load_puzzle(path)`;
`faces` is empty if the puzzle was generated without `--faces`.

Two notebooks walk through it:
[`notebooks/03_2d_puzzle_generation.ipynb`](notebooks/03_2d_puzzle_generation.ipynb)
shows every generation step, and
[`notebooks/04_icp_on_2d_puzzles.ipynb`](notebooks/04_icp_on_2d_puzzles.ipynb)
runs the basic 2D ICP in `src/icp_2d.py` on the ground-truth faces and rebuilds
whole puzzles from them.

## ICP and order search

`src/pengwin_reduction/icp.py` is one ICP for 2D and 3D: `(N, d)` points,
`(d + 1) x (d + 1)` transforms, nearest neighbours via `scipy.spatial.cKDTree`,
the worst 20% of matches ignored, and optional multi-start candidates (12 start
rotations in 2D, 24 in 3D). `src/pengwin_reduction/search.py` finds the cheapest
collision-free reduction order with uniform-cost search over the set of
already reduced fragments, given a collision table; it also holds the
baselines (fixed orders, greedy, brute force).

Both benchmarks take a 2D puzzle run (made with `--faces`) or any folder of 3D
cases: the output of the 3D generator or the clinical `mesh` folder, which use
the same layout. 3D fracture faces are derived from the true poses (vertices
within 2 mm of another fragment when reduced), since the meshes carry no labels.

## Synthetic fracture: one case

The commented single-case walkthrough is in
[`notebooks/01_single_case_synthetic_fracture.ipynb`](notebooks/01_single_case_synthetic_fracture.ipynb).
Start Jupyter with `jupyter lab`, open the notebook, and run its cells in order.
Its final section runs the same validated configuration over every template;
set `BATCH_LIMIT` there for a smaller trial.

The same pipeline can be run without Jupyter:

```bash
python tools/3d_synthetic_data/generate_synthetic_fracture.py \
  data/PENGWIN26_task3_simulation_fractures_train/mask/1.3.6.1.4.1.9328.50.4.0001/LI/template.nii.gz \
  --output results/synthetic_single_case \
  --fragments 4 \
  --seed 42
```

The result contains a fragment label NIfTI, intact and displaced OBJ meshes,
individual fragment meshes, `plan_pl_gt.json`, complete generation metadata,
and a preview. The seed makes every result reproducible. The largest fragment
is fixed by default and the JSON matrices transform each displaced fragment
back to its intact position.

The label image is a lossless partition of the cleaned main component: no
voxels are deliberately removed to form a fracture gap. The exported meshes
are automatically checked for face-connected volume fragments and watertight
edge-manifold surfaces. This is
still a geometric baseline rather than a biomechanical simulator; inspect the
preview, and add anatomical exclusion zones and collision checks before using
large generated batches as final training data.

## Synthetic fractures: all cases

Pass the simulation `mask` directory instead of one file to process every
intact `template.nii.gz` below it:

```bash
python tools/3d_synthetic_data/generate_synthetic_fracture.py \
  data/PENGWIN26_task3_simulation_fractures_train/mask \
  --output results/synthetic_batch \
  --seed 42
```

The current dataset contains 1,440 templates (480 cases with `LI`, `RI`, and
`SA`). Existing `fracture_*.nii.gz` files are deliberately ignored. Outputs
mirror the input hierarchy, for example
`results/synthetic_batch/<case-id>/LI/`. Each case receives a stable seed
derived from the master seed and its relative path, so cases differ while a
repeated batch remains reproducible.

Completed compatible cases are skipped automatically when a run is resumed.
Use `--overwrite` to regenerate them, `--limit 3` for a small trial, and
`--no-preview` to omit PNG rendering. Progress and failures are recorded in
`results/synthetic_batch/batch_summary.json`; a failed geometry does not stop
the remaining cases unless `--fail-fast` is supplied. A full batch can require
tens of gigabytes, so test with `--limit` before starting all cases.

The same operation is available from Python or a notebook:

```python
from pengwin_reduction.synthetic_fracture import generate_batch

summary = generate_batch(
    REPO_ROOT / "data/PENGWIN26_task3_simulation_fractures_train/mask",
    REPO_ROOT / "results/synthetic_batch",
    master_seed=42,
    config=config,
    make_preview=True,
    progress_callback=print,
)
```

## Plan

1. 2D puzzles to build and debug the pipeline.
2. Must have: A* plans a collision-free reduction order on simulated PENGWIN cases with known final positions, compared with "largest first", "smallest first", random and greedy.
3. Should have: ICP + search find the final positions, then the order is planned.
4. If time allows: the same on clinical cases.
