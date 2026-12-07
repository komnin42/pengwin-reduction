"""Command line of the 3D generator (``pengwin-fracture``, scripts/3D_case_generation/case_generator.py)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .batch_generator import generate_batch
from .case_writer import BATCH_SUMMARY_FILENAME
from .fracture_config import FractureConfig, PelvisConfig
from .pelvis_batch_generator import generate_pelvis_batch
from .single_case_generator import generate_single_case


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create reproducible 3-5 fragment synthetic fractures from one NIfTI mask "
            "or every template mask below a directory."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="one .nii/.nii.gz mask, or a directory containing template.nii.gz files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output directory; defaults to results/synthetic_single_case for a file "
            "and results/synthetic_batch for a directory"
        ),
    )
    parser.add_argument("--fragments", type=int, choices=(3, 4, 5), help="default: randomly choose 3-5")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="single-case seed or batch master seed (default: 42)",
    )
    parser.add_argument("--foreground-label", type=float, help="select one label; default: all non-zero voxels")
    parser.add_argument("--roughness-mm", type=float, default=2.0)
    parser.add_argument("--min-fragment-fraction", type=float, default=0.06)
    parser.add_argument("--min-fragment-voxels", type=int, default=1_000)
    parser.add_argument("--max-rotation-deg", type=float, default=12.0)
    parser.add_argument(
        "--translation-mm",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(4.0, 12.0),
    )
    parser.add_argument(
        "--max-displacement-attempts",
        type=int,
        default=15,
        help="how often to move the fragments again if they overlap at the start",
    )
    parser.add_argument(
        "--clinical-displacements",
        action="store_true",
        help="draw every fragment's rotation and movement from the clinical PENGWIN cases",
    )
    parser.add_argument(
        "--pelvis",
        action="store_true",
        help="whole pelvis: input is the mask directory, one case = SA + LI + RI of one sample",
    )
    parser.add_argument(
        "--fragment-files",
        action="store_true",
        help="whole pelvis only: also save one OBJ file per fragment in fragments/ (needs more disk space)",
    )
    parser.add_argument(
        "--pelvis-fragments",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(4, 8),
        help="whole pelvis only: number of pieces (default: 4 8)",
    )
    parser.add_argument("--move-all", action="store_true", help="also move the largest reference fragment")
    parser.add_argument("--no-preview", action="store_true", help="do not render preview.png")
    parser.add_argument("--limit", type=int, help="batch only: process the first N templates")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="batch only: regenerate complete compatible outputs",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="batch only: stop at the first failed case instead of recording and continuing",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.input.exists():
        parser.error(f"input does not exist: {args.input}")

    config = replace(
        FractureConfig(),
        n_fragments=args.fragments,
        roughness_mm=args.roughness_mm,
        min_fragment_fraction=args.min_fragment_fraction,
        min_fragment_voxels=args.min_fragment_voxels,
        max_rotation_deg=args.max_rotation_deg,
        translation_min_mm=args.translation_mm[0],
        translation_max_mm=args.translation_mm[1],
        keep_largest_fixed=not args.move_all,
        max_displacement_attempts=args.max_displacement_attempts,
        displacement_model="clinical" if args.clinical_displacements else "uniform",
    )

    if args.pelvis:
        if not args.input.is_dir():
            parser.error("--pelvis needs the mask directory as input")
        output = args.output or Path("results/synthetic_pelvis_batch")
        summary = generate_pelvis_batch(
            args.input,
            output,
            master_seed=args.seed,
            config=config,
            pelvis_config=PelvisConfig(min_fragments=args.pelvis_fragments[0], max_fragments=args.pelvis_fragments[1]),
            make_preview=not args.no_preview,
            limit=args.limit,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            progress_callback=print,
            save_fragment_files=args.fragment_files,
        )
        counts = summary["summary"]
        print(
            f"Batch complete: {counts['created']} created, {counts['skipped']} skipped, "
            f"{counts['failed']} failed"
        )
        print(f"Summary: {Path(summary['output_root']) / BATCH_SUMMARY_FILENAME}")
        return

    if args.input.is_dir():
        output = args.output or Path("results/synthetic_batch")
        summary = generate_batch(
            args.input,
            output,
            master_seed=args.seed,
            config=config,
            foreground_label=args.foreground_label,
            make_preview=not args.no_preview,
            limit=args.limit,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
            progress_callback=print,
        )
        counts = summary["summary"]
        print(
            f"Batch complete: {counts['created']} created, {counts['skipped']} skipped, "
            f"{counts['failed']} failed"
        )
        print(f"Summary: {Path(summary['output_root']) / BATCH_SUMMARY_FILENAME}")
        if counts["failed"]:
            raise SystemExit(1)
        return

    if args.limit is not None:
        parser.error("--limit can only be used when input is a directory")
    if args.overwrite:
        parser.error("--overwrite can only be used when input is a directory")
    if args.fail_fast:
        parser.error("--fail-fast can only be used when input is a directory")
    output = args.output or Path("results/synthetic_single_case")
    metadata = generate_single_case(
        args.input,
        output,
        seed=args.seed,
        config=config,
        foreground_label=args.foreground_label,
        make_preview=not args.no_preview,
    )
    print(f"Created {metadata['n_fragments']} fragments in {metadata['output_directory']}")
    print(f"Anchor fragment: {metadata['anchor_fragment_id'] or 'none'}")
    print("Ground truth: plan_pl_gt.json")
    print("Preview: preview.png" if not args.no_preview else "Preview disabled")


if __name__ == "__main__":
    main()
