# Putting Broken Pelvises Back Together with Search

Intro to AI semester project (University of Bern). Team: Daksahaini Chellappah, Teodor Kalinov, Sheryl Lin, Severin Vroomen.

We extend PENGWIN 2026 Task 3 (fracture reduction planning). Task 3 asks *where* each bone fragment goes. We also plan *in which order* the fragments can be moved back without one passing through another, using A* search. ICP proposes candidate positions; the search picks positions and order.

## Setup

```bash
conda env create -f environment.yml
conda activate pengwin
```

The environment installs `src/pengwin_reduction` in editable mode; the scripts and notebooks import it from there (without conda: `pip install -e .`).

Download the PENGWIN 2026 Task 3 data into `data/` (see [`data/README.md`](data/README.md)). The data is not part of this repo.

## Where to start (for reviewers)

| Notebook | What it shows |
|---|---|
| `notebooks/05_reduction_order_search.ipynb` | The idea on a tiny example: why the order matters, and how the search finds a collision-free order |
| `notebooks/06_ucs_on_2d_puzzles.ipynb` | Main 2D result: ICP + UCS with cost = fit + 5 × collision, compared with greedy and brute force (with GIFs) |
| `notebooks/07_ucs_on_3d_cases.ipynb` | The same method in 3D, step by step on one synthetic 3D fracture |
| `notebooks/08_ucs_3d_test_cases.ipynb` | 3D results on 30 synthetic test cases: UCS vs. greedy vs. largest first |

Helper notebooks: `00_*` (ICP tutorials, only for reference), `01` (synthetic 3D fractures), `02`–`04` (2D puzzles and 2D ICP), `03_overlap_fix` (fix for overlapping fragments in the generator).
The results notebooks (06, 07, 08) explain their goal, method, results and limits at the top.

On a Mac with Apple chip, Open3D needs older versions, otherwise the Jupyter kernel crashes:

```bash
pip install "open3d==0.18.0" "numpy<2" "pandas<3" "nibabel<5.4"
```

## Scripts

| Script | What it does | Run |
|---|---|---|
| `scripts/3D_clinical_analysis/clinical_case_plotter.py` | Shows one case before and after applying the ground-truth plan (PNG, or interactive with `--open3d`) | `python scripts/3D_clinical_analysis/clinical_case_plotter.py <case>/peripelvic-fracture-fragments.obj <case>/plan_pl_gt.json --open3d` |
| `scripts/3D_clinical_analysis/clinical_dataset_summarizer.py` | Per case and fragment: how many fragments move, and by how much (rotation, mm). Writes CSVs and histograms | `python scripts/3D_clinical_analysis/clinical_dataset_summarizer.py clinical=data/PENGWIN26_task3_clinical_fractures_train/mesh` |
| `scripts/3D_clinical_analysis/clinical_order_checker.py` | Moves every fragment along a straight path to its ground-truth position, tries every order and counts collisions (both directions). Shows whether the order matters and where "largest first" gets stuck | `python scripts/3D_clinical_analysis/clinical_order_checker.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 170` |
| `scripts/3D_clinical_analysis/ground_truth_fit_checker.py` | Gaps and overlaps between touching fragments in the ground-truth reduction (the basis for the 2 mm collision allowance) | `python scripts/3D_clinical_analysis/ground_truth_fit_checker.py data/PENGWIN26_task3_clinical_fractures_train/mesh --n 20` |
| `scripts/3D_case_generation/case_generator.py` | Splits one NIfTI mask, or every template below a directory, into 3–5 connected fragments and exports exact ground truth | `python scripts/3D_case_generation/case_generator.py <file-or-directory> --seed 42` |
| `scripts/3D_case_generation/case_preparer.py` | Adds fracture faces and the start-overlap check to generated cases; `--order-check` keeps cases where the order matters; writes the tune/test split | `python scripts/3D_case_generation/case_preparer.py results/synthetic_pelvis_batch --order-check` |
| `scripts/3D_case_generation/overlap_fix_plotter.py` | Pictures of sample points that stick into another fragment, old vs. new generator | `python scripts/3D_case_generation/overlap_fix_plotter.py <old-batch> <new-batch> --find 3` |
| `scripts/2D_case_generation/puzzle_generator.py` | Generates 2D puzzles (`simple` or `jagged`) | `python scripts/2D_case_generation/puzzle_generator.py jagged --n 50 --fragments 3 4 --faces` |
| `scripts/2D_case_generation/puzzle_plotter.py` | Shows one 2D puzzle and its reduction | `python scripts/2D_case_generation/puzzle_plotter.py <puzzle>` |
| `scripts/2D_order_check/puzzle_order_checker.py` | Counts collision-free reduction orders of 2D puzzles | `python scripts/2D_order_check/puzzle_order_checker.py <puzzle-run>` |
| `scripts/order_benchmark/order_benchmark_runner.py` | Order search (UCS / A*) vs. largest first, smallest first, greedy and random, on 2D or 3D cases | `python scripts/order_benchmark/order_benchmark_runner.py <cases> --n 30 --with-astar --tol 1 2 3` |

## Synthetic fracture: one case

The commented single-case walkthrough is in
[`notebooks/01_single_case_synthetic_fracture.ipynb`](notebooks/01_single_case_synthetic_fracture.ipynb).
Start Jupyter with `jupyter lab`, open the notebook, and run its cells in order.
Its final section runs the same validated configuration over every template;
set `BATCH_LIMIT` there for a smaller trial.

The same pipeline can be run without Jupyter:

```bash
python scripts/3D_case_generation/case_generator.py \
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
python scripts/3D_case_generation/case_generator.py \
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
from pengwin_reduction.case_generation_3d import generate_batch

summary = generate_batch(
    REPO_ROOT / "data/PENGWIN26_task3_simulation_fractures_train/mask",
    REPO_ROOT / "results/synthetic_batch",
    master_seed=42,
    config=config,
    make_preview=True,
    progress_callback=print,
)
```

## Plan and status

1. 2D puzzles to build and debug the pipeline. **Done** (notebooks 03, 04, 06).
2. Must have: A* plans a collision-free reduction order on simulated PENGWIN cases with known final positions, compared with "largest first", "smallest first", random and greedy. **Done** (notebook 05, `scripts/order_benchmark/order_benchmark_runner.py`).
3. Should have: ICP + search find the final positions, then the order is planned. **Done in 2D** (notebook 06), **first step in 3D** (notebooks 07, 08).
4. If time allows: the same on clinical cases. **Not done yet.** Our 3D tests (notebooks 07, 08) use synthetic fractures of real pelvis shapes, moved by amounts measured in the clinical cases (`results/pelvis_clinical/`). Next steps: a stronger collision term, so the order is also collision-free in 3D, and then the real clinical cases.
