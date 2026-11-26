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
