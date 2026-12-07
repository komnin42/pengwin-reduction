"""Tests for the synthetic fracture generator (src/pengwin_reduction/case_generation_3d/).

Run all tests with:  python -m pytest tests

Each test builds a small fake bone (an egg shape) instead of a real CT mask, so the tests
are fast and don't need the PENGWIN data.
"""
from dataclasses import asdict
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

# Let Python find the code in src/ and scripts/ without installing the project.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from pengwin_reduction.case_generation_3d import (
    FractureConfig,
    contact_pivots,
    discover_pelvis_samples,
    away_from_neighbour_directions,
    Mesh,
    clean_mask,
    derive_case_seed,
    discover_template_masks,
    find_start_overlaps,
    generate_batch,
    generate_pelvis_batch,
    generate_pelvis_case,
    generate_single_case,
    load_clinical_displacements,
    PelvisConfig,
    labels_to_meshes,
    mesh_topology,
    sample_fragment_displacements,
    split_mask_into_fragments,
    validate_fragment_labels,
    write_multi_object_obj,
)
from pengwin_reduction.case_data_assembly.mesh_reader import load_obj
from pengwin_reduction.point_geometry.point_transformer import apply_transform

# Some tests need nibabel (to read/write NIfTI files). They are skipped if it is not installed.
NIBABEL_AVAILABLE = importlib.util.find_spec("nibabel") is not None


# Tests for one case: cutting the bone, making meshes, moving the fragments, saving the files.
class SyntheticFractureTests(unittest.TestCase):
    # Runs once before all tests of this class: build the fake bone and the settings.
    @classmethod
    def setUpClass(cls):
        # A 48 x 44 x 40 voxel grid with coordinates from -1 to 1.
        x, y, z = np.ogrid[-1:1:48j, -1:1:44j, -1:1:40j]
        # A small, asymmetric bone-like volume keeps the test fast.
        cls.mask = (x * x / 0.90**2 + y * y / 0.72**2 + z * z / 0.58**2) < 1
        # Cut away one corner, so the shape is not perfectly symmetric.
        cls.mask &= ~((x > 0.20) & (y > 0.15) & (z > 0.10))
        cls.mask, _ = clean_mask(cls.mask)
        # Affine = how voxel numbers turn into millimetres. Different voxel sizes (1.1, 0.9, 1.3 mm),
        # a flipped x axis and a shift, to check that the code handles real-world coordinates.
        cls.affine = np.array(
            [[-1.1, 0, 0, 50], [0, 0.9, 0, -20], [0, 0, 1.3, 5], [0, 0, 0, 1]],
            dtype=float,
        )
        # Smaller minimum sizes than the default, because the fake bone is much smaller than a real one.
        cls.config = FractureConfig(
            n_fragments=4,
            min_fragment_voxels=120,
            min_fragment_fraction=0.035,
            split_attempts_per_fragment=60,
            roughness_mm=1.2,
        )

    # Cutting the bone: the same seed must give the same fragments, every fragment must be
    # one connected piece, and together they must contain exactly all bone voxels (none lost).
    def test_split_is_exact_connected_and_reproducible(self):
        # Cut the same bone twice with the same seed (123).
        labels_a, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(123), self.config
        )
        labels_b, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(123), self.config
        )
        # Both results must be exactly the same (reproducible).
        np.testing.assert_array_equal(labels_a, labels_b)
        # The fragments must be valid: 4 labels, each one connected piece.
        report = validate_fragment_labels(labels_a, self.mask, 4)
        self.assertTrue(report["valid"])
        # All fragments together = all bone voxels, so nothing was lost.
        self.assertEqual(sum(item["voxels"] for item in report["fragments"]), int(self.mask.sum()))

    # Meshes and moving: every fragment mesh must be closed (no holes), the biggest fragment
    # (anchor) must not move, and moving a fragment and then applying the inverse matrix
    # must bring it back exactly (this is what plan_pl_gt.json relies on).
    def test_mesh_displacements_round_trip(self):
        labels, _ = split_mask_into_fragments(
            self.mask, self.affine, 4, np.random.default_rng(7), self.config
        )
        report = validate_fragment_labels(labels, self.mask, 4)
        meshes = labels_to_meshes(labels, self.affine)
        # Every mesh must be closed and clean ("watertight").
        for mesh in meshes.values():
            self.assertTrue(mesh_topology(mesh)["watertight_edge_manifold"])
        counts = {item["fragment_id"]: item["voxels"] for item in report["fragments"]}
        centroid = np.mean(np.vstack([mesh.vertices for mesh in meshes.values()]), axis=0)
        # Move the fragments (rotation + shift) with seed 99.
        transforms, _, anchor = sample_fragment_displacements(
            meshes, counts, centroid, np.random.default_rng(99), self.config
        )
        # There must be an anchor, and its matrix must be the identity (= no movement).
        self.assertIsNotNone(anchor)
        np.testing.assert_allclose(transforms[anchor], np.eye(4))
        # Move every fragment and move it back with the inverse matrix:
        # it must end up exactly where it started.
        for fragment_id, mesh in meshes.items():
            displaced = apply_transform(transforms[fragment_id], mesh.vertices)
            recovered = apply_transform(np.linalg.inv(transforms[fragment_id]), displaced)
            np.testing.assert_allclose(recovered, mesh.vertices, atol=1e-9)

    def test_start_overlap_check(self):
        # Check find_start_overlaps with two simple 10 mm cubes:
        #  - side by side (moved 10 mm): they only touch -> no overlap
        #  - moved only 5 mm: half of one cube is inside the other -> overlap
        # Make a 10 x 10 x 10 voxel cube (1 voxel = 1 mm) and turn it into a mesh.
        box = np.zeros((14, 14, 14), dtype=bool)
        box[2:12, 2:12, 2:12] = True
        cube = labels_to_meshes(box.astype(np.uint8), np.eye(4))["1"]
        # Two copies of the cube, the second one moved along x.
        touching = {"1": cube, "2": Mesh(cube.vertices + [10.0, 0, 0], cube.faces)}
        overlapping = {"1": cube, "2": Mesh(cube.vertices + [5.0, 0, 0], cube.faces)}
        # Touching cubes: empty list = no overlap found.
        self.assertEqual(find_start_overlaps(touching, self.config), [])
        # Overlapping cubes: the pair ("1", "2") is found.
        self.assertEqual(find_start_overlaps(overlapping, self.config)[0]["pair"], ["1", "2"])

    def test_away_from_neighbour_directions(self):
        # Two 10 mm cubes side by side along x, touching at x = 12 mm.
        # Cube 1 (left) should be pushed to the left (-x), cube 2 (right) to the right (+x).
        box = np.zeros((14, 14, 14), dtype=bool)
        box[2:12, 2:12, 2:12] = True
        cube = labels_to_meshes(box.astype(np.uint8), np.eye(4))["1"]
        meshes = {"1": cube, "2": Mesh(cube.vertices + [10.0, 0, 0], cube.faces)}
        directions = away_from_neighbour_directions(meshes)
        np.testing.assert_allclose(directions["1"], [-1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(directions["2"], [1, 0, 0], atol=1e-6)

    # Saving: the OBJ files written by the generator must be readable by load_obj
    # (scripts/3D_clinical_analysis/clinical_case_plotter.py), the loader the rest of the project uses.
    def test_obj_is_compatible_with_existing_loader(self):
        # Two tiny meshes, one triangle each.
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
        # Write them into a temporary folder (deleted after the test) and read them back.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fragments.obj"
            write_multi_object_obj(meshes, path)
            loaded = load_obj(path)
        # Same fragment ids, same points and same triangles as before.
        self.assertEqual(set(loaded), {"1", "2"})
        for fragment_id in meshes:
            np.testing.assert_allclose(loaded[fragment_id][0], meshes[fragment_id].vertices)
            np.testing.assert_array_equal(loaded[fragment_id][1], meshes[fragment_id].faces)

    # Whole pipeline for one case: from a NIfTI mask to all output files.
    # Also checks that running it again in the same folder removes old leftover files.
    @unittest.skipUnless(NIBABEL_AVAILABLE, "nibabel is not installed in the active environment")
    def test_end_to_end_nifti_export_and_stale_cleanup(self):
        import nibabel as nib

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_path = folder / "input.nii.gz"
            output_dir = folder / "output"
            # Save the fake bone as a NIfTI file, like a real template.nii.gz.
            nib.save(nib.Nifti1Image(self.mask.astype(np.uint8), self.affine), input_path)

            # Run the whole generator on it.
            metadata = generate_single_case(
                input_path,
                output_dir,
                seed=123,
                config=self.config,
                make_preview=False,
            )
            # The label file must contain background (0) and the fragments 1-4,
            # and keep the same affine (same millimetre coordinates) as the input.
            output_image = nib.load(output_dir / "fracture_labels.nii.gz")
            output_labels = np.asanyarray(output_image.dataobj)
            self.assertEqual(np.unique(output_labels).tolist(), [0, 1, 2, 3, 4])
            np.testing.assert_allclose(output_image.affine, self.affine)
            # All fragments valid and all meshes closed.
            self.assertTrue(metadata["validation"]["valid"])
            self.assertTrue(all(x["mesh_topology"]["watertight_edge_manifold"] for x in metadata["fragments"].values()))
            # The accepted displacement has no start overlap.
            self.assertEqual(metadata["displacement_attempts"][-1]["overlaps"], [])

            # The ground truth file must have one entry per fragment.
            plan = json.loads((output_dir / "plan_pl_gt.json").read_text(encoding="utf-8"))
            self.assertEqual([entry["fragment_id"] for entry in plan], ["1", "2", "3", "4"])

            # A repeated run owns and cleans only its known generated artefacts.
            stale_fragment = output_dir / "fragments" / "fragment_99_intact.obj"
            stale_preview = output_dir / "preview.png"
            # Put two fake old files in the folder, then run the generator again.
            # Afterwards they must be gone.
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


# Tests for many cases at once (generate_batch).
# Most of them use a fake generator (see _fake_generate_single_case), so they only test
# the batch logic (finding files, seeds, skipping, failures) and run in a second.
class SyntheticFractureBatchTests(unittest.TestCase):
    # Helper: create an empty placeholder file at root/relative_path.
    @staticmethod
    def _create_input(root: Path, relative_path: str) -> Path:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test placeholder")
        return path

    # Helper: pretends to be generate_single_case. It does not cut anything,
    # it only writes all the output files a real run would write (with dummy content).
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

    # Finding inputs: only files called template.nii / template.nii.gz are used.
    # The ready-made fracture_*.nii.gz files and other files must be ignored.
    def test_discovery_only_finds_exact_template_names(self):
        with tempfile.TemporaryDirectory() as folder:
            # .resolve() gives the real path. On macOS the temp folder /var/... is a link to
            # /private/var/..., and discover_template_masks returns real paths, so the test
            # must compare against the real path too.
            root = Path(folder).resolve()
            self._create_input(root, "case_b/RI/template.nii.gz")
            self._create_input(root, "case_a/LI/template.nii")
            self._create_input(root, "case_a/LI/fractures/fracture_1.nii.gz")
            self._create_input(root, "case_a/LI/other.nii.gz")

            # Only the two template files are found, sorted by path.
            found = [path.relative_to(root).as_posix() for path in discover_template_masks(root)]
            self.assertEqual(found, ["case_a/LI/template.nii", "case_b/RI/template.nii.gz"])

            # An empty folder must give an error.
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                discover_template_masks(empty)

            # Two templates in the same folder would write into the same output folder -> error.
            duplicate_root = root / "duplicates"
            self._create_input(duplicate_root, "case/LI/template.nii")
            self._create_input(duplicate_root, "case/LI/template.nii.gz")
            with self.assertRaisesRegex(ValueError, "share one output directory"):
                discover_template_masks(duplicate_root)

    # Seeds: each case gets its own seed from the master seed and its path.
    # Same input -> same seed; other case or other master seed -> different seed.
    def test_case_seeds_are_stable_distinct_and_order_independent(self):
        li = derive_case_seed(42, "case/LI/template.nii.gz")
        self.assertEqual(li, derive_case_seed(42, "case/LI/template.nii.gz"))
        self.assertNotEqual(li, derive_case_seed(42, "case/RI/template.nii.gz"))
        self.assertNotEqual(li, derive_case_seed(43, "case/LI/template.nii.gz"))

    # Batch: output folders mirror the input folders, every case gets its own seed,
    # and a second run skips cases that are already complete.
    def test_batch_preserves_paths_uses_unique_seeds_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_root = folder / "inputs"
            output_root = folder / "outputs"
            self._create_input(input_root, "case_a/LI/template.nii.gz")
            self._create_input(input_root, "case_a/RI/template.nii.gz")
            self._create_input(input_root, "case_a/SA/template.nii.gz")
            # 3 inputs, but limit=2 -> only the first 2 are made.
            # mock.patch swaps the real generator for the fake one during this block.
            config = FractureConfig(n_fragments=3)

            with mock.patch(
                "pengwin_reduction.case_generation_3d.batch_generator.generate_single_case",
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
            # Generator called twice, 2 cases created, none failed, output folders like the input,
            # two different seeds, and a batch_summary.json was written.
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
                "pengwin_reduction.case_generation_3d.batch_generator.generate_single_case",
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
            # Second run: both cases are complete already -> generator not called, both skipped.
            generator.assert_not_called()
            self.assertEqual(resumed["summary"]["skipped"], 2)

            # Empty one output file of case_a/LI (as if a run was cut off). The next run must
            # make only this case again and skip the other.
            (output_root / "case_a/LI/reduced-fragments.obj").write_bytes(b"")
            with mock.patch(
                "pengwin_reduction.case_generation_3d.batch_generator.generate_single_case",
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
            # Only the broken case was made again.
            self.assertEqual(generator.call_count, 1)
            self.assertEqual(repaired["summary"]["created"], 1)
            self.assertEqual(repaired["summary"]["skipped"], 1)

            with mock.patch(
                "pengwin_reduction.case_generation_3d.batch_generator.generate_single_case",
                side_effect=self._fake_generate_single_case,
            ) as generator:
                generate_batch(
                    input_root,
                    output_root,
                    master_seed=123,
                    config=config,
                    make_preview=False,
                    limit=2,
                    # overwrite=True: make every case again, even complete ones.
                    overwrite=True,
                )
            self.assertEqual(generator.call_count, 2)

    # Failures: if one case fails, the batch notes the error and goes on with the next case.
    def test_batch_records_failure_and_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            input_root = folder / "inputs"
            output_root = folder / "outputs"
            self._create_input(input_root, "case/LI/template.nii.gz")
            self._create_input(input_root, "case/RI/template.nii.gz")

            # Fake generator that fails for LI and works for RI.
            def generate_or_fail(input_path, *args, **kwargs):
                if Path(input_path).parent.name == "LI":
                    raise RuntimeError("no valid split")
                return self._fake_generate_single_case(input_path, *args, **kwargs)

            with mock.patch(
                "pengwin_reduction.case_generation_3d.batch_generator.generate_single_case",
                side_effect=generate_or_fail,
            ) as generator:
                summary = generate_batch(
                    input_root,
                    output_root,
                    config=FractureConfig(n_fragments=3),
                    make_preview=False,
                )

            # Both cases tried: 1 created, 1 failed, and the error is saved in the summary.
            self.assertEqual(generator.call_count, 2)
            self.assertEqual(summary["summary"]["created"], 1)
            self.assertEqual(summary["summary"]["failed"], 1)
            failed = next(case for case in summary["cases"] if case["status"] == "failed")
            self.assertEqual(failed["error_type"], "RuntimeError")
            self.assertEqual(failed["error"], "no valid split")

    # Real batch (no fake generator) on one small fake bone: all output files must exist.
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


@unittest.skipUnless(NIBABEL_AVAILABLE, "nibabel is not installed in the active environment")
class WholePelvisTests(unittest.TestCase):
    """Whole pelvis = SA + LI + RI of one sample in one case.

    The fake sample has three egg-shaped bones. Like in the PENGWIN data, every bone has
    its own voxel grid (different size and origin), but all are in the same world mm.
    """

    @staticmethod
    def _make_sample(root: Path) -> Path:
        import nibabel as nib

        sample = root / "sample_1"
        # (bone, centre of the egg in world mm). SA in the middle, LI left, RI right.
        for bone, centre in (("SA", (0.0, 0.0, 0.0)), ("LI", (-45.0, 0.0, 5.0)), ("RI", (45.0, 0.0, 5.0))):
            x, y, z = np.ogrid[-1:1:44j, -1:1:40j, -1:1:36j]
            mask = (x * x / 0.9**2 + y * y / 0.7**2 + z * z / 0.6**2) < 1
            affine = np.eye(4)
            affine[:3, 3] = np.array(centre) - np.array([22.0, 20.0, 18.0])  # grid origin, 1 mm voxels
            folder = sample / bone
            folder.mkdir(parents=True)
            nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), folder / "template.nii.gz")
        return sample

    def setUp(self):
        self.config = FractureConfig(min_fragment_voxels=150, min_fragment_fraction=0.05, roughness_mm=1.0)

    def test_pelvis_case(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            sample = self._make_sample(folder / "inputs")
            metadata = generate_pelvis_case(sample, folder / "out", seed=3, config=self.config, make_preview=False)

            # 4-8 pieces, ids in the PENGWIN ranges, and the bone saved for every piece.
            ids = list(metadata["fragments"])
            self.assertTrue(4 <= len(ids) <= 8)
            for fid in ids:
                bone = metadata["fragments"][fid]["bone"]
                self.assertIn(int(fid), {"SA": range(1, 101), "LI": range(101, 201), "RI": range(201, 301)}[bone])
            # The anchor is the largest sacrum piece and does not move.
            anchor = metadata["anchor_fragment_id"]
            self.assertEqual(metadata["fragments"][anchor]["bone"], "SA")
            sa_ids = metadata["bones"]["SA"]["fragment_ids"]
            self.assertEqual(anchor, max(sa_ids, key=lambda f: metadata["fragments"][f]["voxels"]))
            plan = {e["fragment_id"]: np.array(e["transformation"]) for e in
                    json.loads((folder / "out" / "plan_pl_gt.json").read_text())}
            np.testing.assert_allclose(plan[anchor], np.eye(4))
            self.assertEqual(set(plan), set(ids))
            # No overlap in the accepted displacement.
            self.assertEqual(metadata["displacement_attempts"][-1]["overlaps"], [])
            # The fragment OBJ files can be read by the loader the rest of the project uses.
            loaded = load_obj(folder / "out" / "peripelvic-fracture-fragments.obj")
            self.assertEqual(set(loaded), set(ids))
            for bone in ("SA", "LI", "RI"):
                self.assertTrue((folder / "out" / f"fracture_labels_{bone}.nii.gz").is_file())

    def test_pelvis_batch_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self._make_sample(folder / "inputs")
            (folder / "inputs" / "not_a_sample").mkdir()  # no templates -> ignored
            self.assertEqual([p.name for p in discover_pelvis_samples(folder / "inputs")], ["sample_1"])

            summary = generate_pelvis_batch(folder / "inputs", folder / "outputs", config=self.config, make_preview=False)
            self.assertEqual(summary["summary"]["created"], 1)
            self.assertEqual(summary["cases"][0]["output_directory"], "sample_1")
            # Second run: the case is complete -> skipped, not made again.
            again = generate_pelvis_batch(folder / "inputs", folder / "outputs", config=self.config, make_preview=False)
            self.assertEqual(again["summary"]["skipped"], 1)

    def test_contact_pivots(self):
        # Two 10 mm cubes side by side along x, touching at the face x = 11.5 mm.
        # Cube 2 touches the fixed cube 1, so it rotates about the middle of that face.
        box = np.zeros((14, 14, 14), dtype=bool)
        box[2:12, 2:12, 2:12] = True
        cube = labels_to_meshes(box.astype(np.uint8), np.eye(4))["1"]
        meshes = {"1": cube, "2": Mesh(cube.vertices + [10.0, 0, 0], cube.faces)}
        pivots, touches_anchor = contact_pivots(meshes, anchor_id="1")
        self.assertEqual(touches_anchor, {"2"})
        self.assertNotIn("1", pivots)  # the anchor does not move, so it needs no pivot
        self.assertLess(abs(pivots["2"][0] - 11.5), 0.5)  # on (or right next to) the touching face
        np.testing.assert_allclose(pivots["2"][1:], cube.vertices.mean(axis=0)[1:], atol=0.5)

    def test_pelvis_config_checks(self):
        with self.assertRaises(ValueError):
            PelvisConfig(min_fragments=9, max_fragments=8)
        with self.assertRaises(ValueError):
            PelvisConfig(max_fragments=20)  # more than 2 + 4 + 4 pieces is not possible

class ClinicalDisplacementTests(unittest.TestCase):
    """displacement_model="clinical": rotation and movement come from real clinical fragments."""

    def test_table_is_shipped(self):
        table = load_clinical_displacements()
        self.assertEqual(table.shape[1], 2)  # (rotation_deg, movement_mm)
        self.assertGreater(len(table), 100)
        self.assertTrue((table >= 0).all())

    def test_fragment_gets_clinical_rotation_and_movement(self):
        # A table with one single pair: every moving fragment must rotate exactly 10 deg and
        # its points must move 8 mm on average (the same "movement" as in the clinical statistics).
        with tempfile.TemporaryDirectory() as folder:
            table_file = Path(folder) / "table.json"
            table_file.write_text(json.dumps({"fragments": [[10.0, 8.0]]}), encoding="utf-8")
            config = FractureConfig(displacement_model="clinical", clinical_displacements_file=str(table_file))
            box = np.zeros((24, 14, 14), dtype=bool)
            box[2:12, 2:12, 2:12] = True
            box[12:22, 2:12, 2:12] = True
            labels = box.astype(np.uint8)
            labels[12:22] *= 2
            meshes = labels_to_meshes(labels, np.eye(4))
            counts = {"1": 1000, "2": 999}  # fragment 1 is the anchor
            centroid = np.vstack([m.vertices for m in meshes.values()]).mean(axis=0)
            transforms, details, anchor = sample_fragment_displacements(
                meshes, counts, centroid, np.random.default_rng(0), config
            )
            self.assertEqual(anchor, "1")
            self.assertAlmostEqual(abs(details["2"]["rotation_deg"]), 10.0)
            moved = apply_transform(transforms["2"], meshes["2"].vertices)
            mean_movement = np.linalg.norm(moved - meshes["2"].vertices, axis=1).mean()
            self.assertAlmostEqual(mean_movement, 8.0, delta=0.1)
            self.assertEqual(details["2"]["clinical_sample"], {"rotation_deg": 10.0, "movement_mm": 8.0})

    def test_unknown_model_is_refused(self):
        with self.assertRaises(ValueError):
            FractureConfig(displacement_model="random")

# Allows running this file directly: python tests/test_synthetic_fracture.py
if __name__ == "__main__":
    unittest.main()
