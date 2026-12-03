from dataclasses import asdict
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from pengwin_reduction.synthetic_fracture import (
    FractureConfig,
    Mesh,
    apply_transform,
    clean_mask,
    derive_case_seed,
    discover_template_masks,
    generate_batch,
    generate_single_case,
    labels_to_meshes,
    mesh_topology,
    sample_fragment_displacements,
    split_mask_into_fragments,
    validate_fragment_labels,
    write_multi_object_obj,
)
from tools.clinic_dataset_analysis.clinical_case_visualizer import load_obj_fragments

NIBABEL_AVAILABLE = importlib.util.find_spec("nibabel") is not None


class SyntheticFractureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y, z = np.ogrid[-1:1:48j, -1:1:44j, -1:1:40j]
        # A small, asymmetric bone-like volume keeps the test fast.
        cls.mask = (x * x / 0.90**2 + y * y / 0.72**2 + z * z / 0.58**2) < 1
        cls.mask &= ~((x > 0.20) & (y > 0.15) & (z > 0.10))
        cls.mask, _ = clean_mask(cls.mask)
        cls.affine = np.array(
            [[-1.1, 0, 0, 50], [0, 0.9, 0, -20], [0, 0, 1.3, 5], [0, 0, 0, 1]],
            dtype=float,
        )
        cls.config = FractureConfig(
            n_fragments=4,
            min_fragment_voxels=120,
            min_fragment_fraction=0.035,
            split_attempts_per_fragment=60,
            roughness_mm=1.2,
        )

    def test_split_is_exact_connected_and_reproducible(self):
        labels_a, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(123), self.config
        )
        labels_b, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(123), self.config
        )
        np.testing.assert_array_equal(labels_a, labels_b)
        report = validate_fragment_labels(labels_a, self.mask, 4)
        self.assertTrue(report["valid"])
        self.assertEqual(sum(item["voxels"] for item in report["fragments"]), int(self.mask.sum()))

    def test_mesh_displacements_round_trip(self):
        labels, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(7), self.config
        )
        report = validate_fragment_labels(labels, self.mask, 4)
        meshes = labels_to_meshes(labels, self.affine)
        for mesh in meshes.values():
            self.assertTrue(mesh_topology(mesh)["watertight_edge_manifold"])
        counts = {item["fragment_id"]: item["voxels"] for item in report["fragments"]}
        centroid = np.mean(np.vstack([mesh.vertices for mesh in meshes.values()]), axis=0)
        transforms, _, anchor = sample_fragment_displacements(
            meshes, counts, centroid, np.random.default_rng(99), self.config
        )
        self.assertIsNotNone(anchor)
        np.testing.assert_allclose(transforms[anchor], np.eye(4))
        for fragment_id, mesh in meshes.items():
            displaced = apply_transform(transforms[fragment_id], mesh.vertices)
            recovered = apply_transform(np.linalg.inv(transforms[fragment_id]), displaced)
            np.testing.assert_allclose(recovered, mesh.vertices, atol=1e-9)

    def test_obj_is_compatible_with_existing_loader(self):
        meshes = {
            "1": Mesh(
                vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
                faces=np.array([[0, 1, 2]], dtype=int),
            ),
            "2": Mesh(
                vertices=np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float),
                faces=np.array([[0, 1, 2]], dtype=int),
            ),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fragments.obj"
            write_multi_object_obj(meshes, path)
            loaded = load_obj_fragments(path)
        self.assertEqual(set(loaded), {"1", "2"})
        for fragment_id in meshes:
            np.testing.assert_allclose(loaded[fragment_id][0], meshes[fragment_id].vertices)
            np.testing.assert_array_equal(loaded[fragment_id][1], meshes[fragment_id].faces)

    @unittest.skipUnless(NIBABEL_AVAILABLE, "nibabel is not installed in the active environment")
    def test_end_to_end_nifti_export_and_stale_cleanup(self):
        import nibabel as nib

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_path = folder / "input.nii.gz"
            output_dir = folder / "output"
            nib.save(nib.Nifti1Image(self.mask.astype(np.uint8), self.affine), input_path)

            metadata = generate_single_case(
                input_path,
                output_dir,
                seed=123,
                config=self.config,
                make_preview=False,
            )
            output_image = nib.load(output_dir / "fracture_labels.nii.gz")
            output_labels = np.asanyarray(output_image.dataobj)
            self.assertEqual(np.unique(output_labels).tolist(), [0, 1, 2, 3, 4])
            np.testing.assert_allclose(output_image.affine, self.affine)
            self.assertTrue(metadata["validation"]["valid"])
            self.assertTrue(all(x["mesh_topology"]["watertight_edge_manifold"] for x in metadata["fragments"].values()))

            plan = json.loads((output_dir / "plan_pl_gt.json").read_text(encoding="utf-8"))
            self.assertEqual([entry["fragment_id"] for entry in plan], ["1", "2", "3", "4"])

            # A repeated run owns and cleans only its known generated artefacts.
            stale_fragment = output_dir / "fragments" / "fragment_99_intact.obj"
            stale_preview = output_dir / "preview.png"
            stale_fragment.write_text("stale", encoding="utf-8")
            stale_preview.write_text("stale", encoding="utf-8")
            generate_single_case(
                input_path,
                output_dir,
                seed=123,
                config=self.config,
                make_preview=False,
            )
            self.assertFalse(stale_fragment.exists())
            self.assertFalse(stale_preview.exists())


class SyntheticFractureBatchTests(unittest.TestCase):
    @staticmethod
    def _create_input(root: Path, relative_path: str) -> Path:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test placeholder")
        return path

    @staticmethod
    def _fake_generate_single_case(
        input_path,
        output_dir,
        *,
        seed,
        config,
        foreground_label,
        make_preview,
    ):
        input_path = Path(input_path).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        fragments_dir = output_dir / "fragments"
        fragments_dir.mkdir(exist_ok=True)
        for filename in (
            "fracture_labels.nii.gz",
            "reduced-fragments.obj",
            "peripelvic-fracture-fragments.obj",
            "plan_pl_gt.json",
        ):
            (output_dir / filename).write_text("complete", encoding="utf-8")
        for fragment_id in range(1, 4):
            for state in ("intact", "displaced"):
                (fragments_dir / f"fragment_{fragment_id}_{state}.obj").write_text(
                    "complete", encoding="utf-8"
                )
        if make_preview:
            (output_dir / "preview.png").write_bytes(b"preview")
        metadata = {
            "source_nifti": str(input_path),
            "output_directory": str(output_dir),
            "seed": seed,
            "config": asdict(config),
            "input": {"selected_foreground_label": foreground_label},
            "validation": {"valid": True},
            "n_fragments": 3,
            "anchor_fragment_id": "1",
            "outputs": {"preview": "preview.png" if make_preview else None},
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        return metadata

    def test_discovery_only_finds_exact_template_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._create_input(root, "case_b/RI/template.nii.gz")
            self._create_input(root, "case_a/LI/template.nii")
            self._create_input(root, "case_a/LI/fractures/fracture_1.nii.gz")
            self._create_input(root, "case_a/LI/other.nii.gz")

            found = [path.relative_to(root).as_posix() for path in discover_template_masks(root)]
            self.assertEqual(found, ["case_a/LI/template.nii", "case_b/RI/template.nii.gz"])

            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                discover_template_masks(empty)

            duplicate_root = root / "duplicates"
            self._create_input(duplicate_root, "case/LI/template.nii")
            self._create_input(duplicate_root, "case/LI/template.nii.gz")
            with self.assertRaisesRegex(ValueError, "share one output directory"):
                discover_template_masks(duplicate_root)

    def test_case_seeds_are_stable_distinct_and_order_independent(self):
        li = derive_case_seed(42, "case/LI/template.nii.gz")
        self.assertEqual(li, derive_case_seed(42, "case/LI/template.nii.gz"))
        self.assertNotEqual(li, derive_case_seed(42, "case/RI/template.nii.gz"))
        self.assertNotEqual(li, derive_case_seed(43, "case/LI/template.nii.gz"))

    def test_batch_preserves_paths_uses_unique_seeds_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_root = folder / "inputs"
            output_root = folder / "outputs"
            self._create_input(input_root, "case_a/LI/template.nii.gz")
            self._create_input(input_root, "case_a/RI/template.nii.gz")
            self._create_input(input_root, "case_a/SA/template.nii.gz")
            config = FractureConfig(n_fragments=3)

            with mock.patch(
                "pengwin_reduction.synthetic_fracture.generate_single_case",
                side_effect=self._fake_generate_single_case,
            ) as generator:
                summary = generate_batch(
                    input_root,
                    output_root,
                    master_seed=123,
                    config=config,
                    make_preview=False,
                    limit=2,
                )
            self.assertEqual(generator.call_count, 2)
            self.assertEqual(summary["summary"]["created"], 2)
            self.assertEqual(summary["summary"]["failed"], 0)
            self.assertEqual(
                [case["output_directory"] for case in summary["cases"]],
                ["case_a/LI", "case_a/RI"],
            )
            self.assertEqual(len({case["seed"] for case in summary["cases"]}), 2)
            self.assertTrue((output_root / "batch_summary.json").is_file())

            with mock.patch(
                "pengwin_reduction.synthetic_fracture.generate_single_case",
                side_effect=self._fake_generate_single_case,
            ) as generator:
                resumed = generate_batch(
                    input_root,
                    output_root,
                    master_seed=123,
                    config=config,
                    make_preview=False,
                    limit=2,
                )
            generator.assert_not_called()
            self.assertEqual(resumed["summary"]["skipped"], 2)

            (output_root / "case_a/LI/reduced-fragments.obj").write_bytes(b"")
            with mock.patch(
                "pengwin_reduction.synthetic_fracture.generate_single_case",
                side_effect=self._fake_generate_single_case,
            ) as generator:
                repaired = generate_batch(
                    input_root,
                    output_root,
                    master_seed=123,
                    config=config,
                    make_preview=False,
                    limit=2,
                )
            self.assertEqual(generator.call_count, 1)
            self.assertEqual(repaired["summary"]["created"], 1)
            self.assertEqual(repaired["summary"]["skipped"], 1)

            with mock.patch(
                "pengwin_reduction.synthetic_fracture.generate_single_case",
                side_effect=self._fake_generate_single_case,
            ) as generator:
                generate_batch(
                    input_root,
                    output_root,
                    master_seed=123,
                    config=config,
                    make_preview=False,
                    limit=2,
                    overwrite=True,
                )
            self.assertEqual(generator.call_count, 2)

    def test_batch_records_failure_and_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_root = folder / "inputs"
            output_root = folder / "outputs"
            self._create_input(input_root, "case/LI/template.nii.gz")
            self._create_input(input_root, "case/RI/template.nii.gz")

            def generate_or_fail(input_path, *args, **kwargs):
                if Path(input_path).parent.name == "LI":
                    raise RuntimeError("no valid split")
                return self._fake_generate_single_case(input_path, *args, **kwargs)

            with mock.patch(
                "pengwin_reduction.synthetic_fracture.generate_single_case",
                side_effect=generate_or_fail,
            ) as generator:
                summary = generate_batch(
                    input_root,
                    output_root,
                    config=FractureConfig(n_fragments=3),
                    make_preview=False,
                )

            self.assertEqual(generator.call_count, 2)
            self.assertEqual(summary["summary"]["created"], 1)
            self.assertEqual(summary["summary"]["failed"], 1)
            failed = next(case for case in summary["cases"] if case["status"] == "failed")
            self.assertEqual(failed["error_type"], "RuntimeError")
            self.assertEqual(failed["error"], "no valid split")

    @unittest.skipUnless(NIBABEL_AVAILABLE, "nibabel is not installed in the active environment")
    def test_batch_end_to_end(self):
        import nibabel as nib

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_path = folder / "inputs/case/LI/template.nii.gz"
            input_path.parent.mkdir(parents=True)
            x, y, z = np.ogrid[-1:1:36j, -1:1:34j, -1:1:32j]
            mask = (x * x / 0.9**2 + y * y / 0.75**2 + z * z / 0.6**2) < 1
            nib.save(nib.Nifti1Image(mask.astype(np.uint8), np.eye(4)), input_path)
            config = FractureConfig(
                n_fragments=3,
                min_fragment_voxels=80,
                min_fragment_fraction=0.03,
                roughness_mm=0.0,
            )

            summary = generate_batch(
                folder / "inputs",
                folder / "outputs",
                master_seed=7,
                config=config,
                make_preview=False,
            )

            self.assertEqual(summary["summary"]["created"], 1)
            case_output = folder / "outputs/case/LI"
            for filename in (
                "fracture_labels.nii.gz",
                "reduced-fragments.obj",
                "peripelvic-fracture-fragments.obj",
                "plan_pl_gt.json",
                "metadata.json",
            ):
                self.assertTrue((case_output / filename).is_file(), filename)


if __name__ == "__main__":
    unittest.main()
