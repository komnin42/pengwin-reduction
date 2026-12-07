from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import LinearRing, Polygon
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pengwin_reduction.collision_detection_2d.move_collision_checker import collides
from pengwin_reduction.collision_detection_2d.path_interpolator import straight_path
from pengwin_reduction.reduction_order_search.puzzle_order_summarizer import order_report
from pengwin_reduction.case_generation_2d.fracture_face_builder import contact_labels, fracture_faces
from pengwin_reduction.case_generation_2d.fracture_line_generator import smooth_noise
from pengwin_reduction.case_generation_2d.outline_splitter import protrusion, split_into_fragments
from pengwin_reduction.case_generation_2d.puzzle_builder import make_puzzle
from pengwin_reduction.case_generation_2d.main import main
from pengwin_reduction.case_data_assembly.puzzle_reader import load_puzzle
from pengwin_reduction.case_generation_2d.puzzle_writer import make_run_dir, save_puzzle
from pengwin_reduction.case_generation_2d.outline_generator import densify, random_convex_polygon
from pengwin_reduction.point_geometry.point_transformer import apply_transform
from pengwin_reduction.point_geometry.rigid_transform_builder import rigid_transform


def test_split_partitions_the_outline():
    """Fragments are connected, cover the outline and do not overlap."""
    rng = np.random.default_rng(0)
    outline = random_convex_polygon(rng)
    pieces = [Polygon(p) for p in split_into_fragments(outline, 5, rng)]
    assert len(pieces) == 5
    assert all(p.is_valid and p.geom_type == "Polygon" for p in pieces)
    assert np.isclose(sum(p.area for p in pieces), Polygon(outline).area, rtol=1e-6)
    assert np.isclose(unary_union(pieces).area, Polygon(outline).area, rtol=1e-6)


def test_plan_restores_intact_shape_and_displaced_fragments_do_not_overlap():
    """Applying the plan rebuilds the outline; fractured fragments stay apart and nearby."""
    rng = np.random.default_rng(1)
    outline = random_convex_polygon(rng)
    fragments, plan = make_puzzle(outline, 4, rng)
    displaced = [Polygon(f) for f in fragments.values()]
    for i, a in enumerate(displaced):
        for b in displaced[i + 1:]:
            assert a.intersection(b).area < 1e-6
    reduced = [Polygon(apply_transform(plan[k], f)) for k, f in fragments.items()]
    assert np.isclose(unary_union(reduced).area, Polygon(outline).area, rtol=1e-6)
    assert sum(np.allclose(T, np.eye(3)) for T in plan.values()) == 1
    shifts = [np.linalg.norm(T[:2, 2]) for T in plan.values()]
    assert max(shifts) < 50.0


def test_save_load_roundtrip(tmp_path):
    """Puzzles survive writing and reading unchanged, with and without faces."""
    fragments, plan = make_puzzle(random_convex_polygon(np.random.default_rng(2)), 3, np.random.default_rng(3))
    faces = fracture_faces(fragments, plan)
    loaded_fragments, loaded_plan, loaded_faces = load_puzzle(save_puzzle(tmp_path / "a", fragments, plan, faces))
    assert loaded_fragments.keys() == fragments.keys() and loaded_faces.keys() == faces.keys()
    for k in fragments:
        assert np.array_equal(loaded_fragments[k], fragments[k])
        assert np.allclose(loaded_plan[k], plan[k])
    for key in faces:
        assert np.array_equal(loaded_faces[key], faces[key])
    assert load_puzzle(save_puzzle(tmp_path / "b", fragments, plan))[2] == {}


def test_faces_lie_on_their_partner_when_reduced():
    """Each face "k_to_j" has a partner "j_to_k" and touches fragment j in the intact pose."""
    rng = np.random.default_rng(7)
    fragments, plan = make_puzzle(random_convex_polygon(rng), 5, rng)
    faces = fracture_faces(fragments, plan)
    for key, points in faces.items():
        k, j = key.split("_to_")
        assert f"{j}_to_{k}" in faces
        partner = LinearRing(apply_transform(plan[j], fragments[j]))
        assert shapely.distance(shapely.points(apply_transform(plan[k], points)), partner).max() < 1e-3


def test_every_level_runs_and_faces_need_the_flag(tmp_path):
    """Both levels generate puzzles; faces.npz is written only with --faces."""
    for level, extra in [("simple", []), ("jagged", [])]:
        for flag in [[], ["--faces"]]:
            out = tmp_path / f"{level}{len(flag)}"
            run_dir = main([level, *extra, "--n", "1", "--seed", "0", "--no-preview", "--output", str(out), *flag])
            assert (run_dir / "puzzle_000" / "fragments.npz").exists()
            assert (run_dir / "puzzle_000" / "faces.npz").exists() == bool(flag)


def test_contact_labels_match_the_cuts():
    """Outer points lie on the original outline, fracture points do not, and contacts are mutual."""
    rng = np.random.default_rng(6)
    outline = random_convex_polygon(rng)
    fragments, plan = make_puzzle(outline, 5, rng)
    contacts = contact_labels(fragments, plan)
    ring = LinearRing(outline)
    pairs = set()
    for k, f in fragments.items():
        on_outline = shapely.distance(shapely.points(apply_transform(plan[k], f)), ring) < 1e-3
        assert on_outline[contacts[k] == 0].all()
        assert (contacts[k] > 0).any()
        assert (~on_outline[contacts[k] > 0]).mean() > 0.9
        pairs |= {(k, str(j)) for j in np.unique(contacts[k][contacts[k] > 0])}
    assert all((j, k) in pairs for k, j in pairs)


def test_straight_path_ends_at_transform():
    """The interpolated path starts at the identity and ends at the target transform."""
    transform = rigid_transform(30.0, (5.0, -2.0), (1.0, 1.0))
    path = straight_path(transform, np.array([3.0, 4.0]), steps=10)
    assert np.allclose(path[0], np.eye(3))
    assert np.allclose(path[-1], transform)


def test_collision_through_an_obstacle():
    """A square sliding through another collides; one sliding past does not."""
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    obstacle = Polygon(square + [3.0, 0.0])
    through = straight_path(rigid_transform(0.0, (6.0, 0.0)), square.mean(axis=0))
    past = straight_path(rigid_transform(0.0, (6.0, 0.0)), square.mean(axis=0) + [0.0, 5.0])
    assert collides(square, through, obstacle, tol=0.1)
    assert not collides(square + [0.0, 5.0], past, obstacle, tol=0.1)


def test_order_report_counts_orders():
    """The report covers every order of the moving fragments."""
    fragments, plan = make_puzzle(random_convex_polygon(np.random.default_rng(4)), 4, np.random.default_rng(5))
    report = order_report(fragments, plan, steps=10)
    assert report["n_moving"] == 3
    assert report["n_orders"] == 6
    assert 0 <= report["n_feasible"] <= 6


def test_convex_polygon_is_dense_convex_and_counter_clockwise():
    """Polygons are valid, convex, counter-clockwise and have points at most 1 mm apart."""
    for seed in range(20):
        outline = random_convex_polygon(np.random.default_rng(seed))
        polygon = Polygon(outline)
        assert polygon.is_valid and polygon.exterior.is_ccw
        assert np.isclose(polygon.area, polygon.convex_hull.area)
        assert np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1).max() <= 1.0 + 1e-9


def test_densify_keeps_corners():
    """Every corner stays in the outline and the edges are split evenly."""
    corners = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]])
    outline = densify(corners, spacing=1.0)
    assert all((outline == c).all(axis=1).any() for c in corners)
    assert len(outline) == 4 + 3 + 5


def test_straight_cuts_of_a_convex_polygon_give_convex_fragments():
    """With roughness=0 and bend=0 every fragment of a convex polygon is convex."""
    rng = np.random.default_rng(8)
    fragments, plan = make_puzzle(random_convex_polygon(rng), 4, rng, roughness=0.0, bend=0.0)
    for f in fragments.values():
        polygon = Polygon(f)
        assert np.isclose(polygon.area, polygon.convex_hull.area, rtol=1e-6)


def test_run_dirs_started_in_the_same_second_differ(tmp_path):
    """A second run in the same second gets a suffix instead of crashing."""
    first, second = make_run_dir(tmp_path, "jagged"), make_run_dir(tmp_path, "jagged")
    assert first != second and first.exists() and second.exists()


def test_smooth_noise_has_the_requested_size_and_does_not_repeat():
    """Noise has the requested rms, is zero for rms 0, and its pattern does not recur."""
    rng = np.random.default_rng(9)
    noise = smooth_noise(rng, 400, 1.0, 5.0)
    assert np.isclose(noise.std(), 1.0) and not smooth_noise(rng, 50, 0.0, 5.0).any()
    x = noise - noise.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
    assert 2 <= np.argmax(ac < 1 / np.e) <= 8
    assert ac[20:200].max() < 0.4


def test_thin_tails_are_measured_and_kept_out_of_puzzles():
    """A long thin tail sticks out far, a square does not, and generated fragments stay below the limit."""
    square = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)])
    tailed = Polygon([(0, 0), (20, 0), (20, 9), (40, 10), (20, 11), (20, 20), (0, 20)])
    assert protrusion(square, 6.0) < 2.0
    assert protrusion(tailed, 6.0) > 10.0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        fragments, plan = make_puzzle(random_convex_polygon(rng), 5, rng)
        for k, f in fragments.items():
            assert protrusion(Polygon(apply_transform(plan[k], f)), 6.0) <= 10.0


def test_corner_touches_are_not_faces():
    """Fragments meeting only at a corner get no face pair; every kept face has a partner with enough points."""
    pieces = [np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
              np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]),
              np.array([[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0]])]
    fragments = {str(i + 1): densify(p) for i, p in enumerate(pieces)}
    identity = {k: np.eye(3) for k in fragments}
    faces = fracture_faces(fragments, identity)
    assert "1_to_2" not in faces and "2_to_1" not in faces
    assert {"1_to_3", "3_to_1", "2_to_3", "3_to_2"} <= faces.keys()
    assert all(len(points) >= 5 for points in faces.values())
