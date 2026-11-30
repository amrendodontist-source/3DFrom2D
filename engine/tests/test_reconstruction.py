import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from canal3d import measure, project, reconstruct  # noqa: E402
from canal3d.case import load_case  # noqa: E402
from canal3d.synthetic import curved_canal, simulate_views  # noqa: E402


def test_metrics_of_known_canal():
    c = curved_canal(straight_mm=10, radius_mm=6, arc_deg=40, plane_deg=0)
    m = measure(c)
    assert m.length_mm == pytest.approx(10 + np.radians(40) * 6, abs=0.01)
    # For a straight part then an arc, the chord to the apex makes half the arc angle.
    assert m.schneider_deg == pytest.approx(20, abs=0.5)
    assert m.radius_mm == pytest.approx(6, abs=0.2)
    assert m.deviation_point_mm == pytest.approx(10, abs=0.3)


def test_straight_canal_reports_no_curve():
    c = curved_canal(straight_mm=15, arc_deg=0.5)
    m = measure(c)
    assert m.schneider_deg == 0
    assert m.radius_mm == float("inf")


@pytest.mark.parametrize("plane", [0, 45, 90])
def test_exact_views_recover_canal(plane):
    c = curved_canal(plane_deg=plane)
    truth = measure(c)
    rec = reconstruct(simulate_views(c, [0, 20]))
    m = measure(rec.points)
    assert m.length_mm == pytest.approx(truth.length_mm, abs=0.1)
    assert m.schneider_deg == pytest.approx(truth.schneider_deg, abs=2)
    assert np.abs(rec.points[:, 2] - np.interp(rec.points[:, 1], c[:, 1], c[:, 2])).max() < 0.15


def test_buccolingual_curve_hidden_on_straight_film_is_found():
    """The case that matters clinically: a curve toward the beam."""
    c = curved_canal(plane_deg=90, arc_deg=40)
    flat = measure(project(c, 0))
    assert flat.schneider_deg == 0  # looks straight on the 0 degree film
    rec = measure(reconstruct(simulate_views(c, [0, 20])).points)
    assert rec.schneider_deg > 17
    assert rec.length_mm > flat.length_mm + 0.25


@pytest.mark.parametrize("angles", [[0, 20], [-20, 0, 20]])
def test_length_within_half_mm_with_tracing_noise(angles):
    c = curved_canal(plane_deg=60, radius_mm=5, arc_deg=50)
    truth = measure(c).length_mm
    errs = []
    for seed in range(15):
        v = simulate_views(c, angles, noise_mm=0.05, seed=seed)
        errs.append(measure(reconstruct(v).points).length_mm - truth)
    assert np.max(np.abs(errs)) < 0.5


def test_needs_angle_difference():
    c = curved_canal()
    with pytest.raises(ValueError):
        reconstruct(simulate_views(c, [0, 2]))


def test_case_file_round_trip(tmp_path):
    c = curved_canal(plane_deg=90)
    mm_per_px = 0.02
    marker_mm = np.array([5.0, -2.0])
    views = []
    for i, a in enumerate([0, 20]):
        shift_px = np.array([13.0 * i, -7.0 * i])  # images not perfectly aligned
        px = (project(c, a) - marker_mm) / mm_per_px + shift_px
        views.append(
            {
                "image": f"v{a}.jpg",
                "angle_deg": a,
                "mm_per_pixel": mm_per_px,
                "marker_px": (shift_px).tolist(),
                "canal_px": np.vstack([px[::20], px[-1:]]).tolist(),
            }
        )
    f = tmp_path / "case.json"
    f.write_text(json.dumps({"tooth": "test", "views": views}))
    _, loaded = load_case(f)
    m = measure(reconstruct(loaded).points)
    assert m.length_mm == pytest.approx(measure(c).length_mm, abs=0.15)


def test_tracer_export_with_rotated_films(tmp_path):
    """tracings.json from the Canal Tracer page, roots running left-right."""
    c = curved_canal(plane_deg=90)
    views = []
    for a in [0, 20]:
        px = project(c, a) / 0.0148 + [300, 200]
        px = np.vstack([px[::15], px[-1:]])[:, ::-1]  # film rotated 90 degrees
        views.append({"image": f"{a}.jpg", "angle_deg": a, "mm_per_pixel": 0.0148,
                      "marker_px": [200, 300], "canals_px": {"P": px.tolist(), "MB": []}})
    f = tmp_path / "tracings.json"
    f.write_text(json.dumps({"tool": "canal-tracer", "roots_run": "left-right", "views": views}))
    _, loaded = load_case(f, "P")
    m = measure(reconstruct(loaded).points)
    assert m.length_mm == pytest.approx(measure(c).length_mm, abs=0.15)


def _molar():
    return {
        "MB": curved_canal(straight_mm=12, radius_mm=6, arc_deg=35, plane_deg=180, depth_mm=8) + [-3, 0, 0],
        "ML": curved_canal(straight_mm=11, radius_mm=7, arc_deg=30, plane_deg=150, depth_mm=3) + [-2.5, 0, 0],
        "D": curved_canal(straight_mm=13, radius_mm=8, arc_deg=25, plane_deg=10, depth_mm=5.5) + [3, 0, 0],
    }


@pytest.mark.parametrize("angles", [[0, 20], [-20, 0, 20]])
def test_alignment_removes_sensor_movement(angles):
    from canal3d.register import reconstruct_tooth

    canals = _molar()
    rng = np.random.default_rng(3)
    films = []
    for i, a in enumerate(angles):
        phi = 0 if i == 0 else np.radians(5 * (-1) ** i)
        s = 1 if i == 0 else 1.02
        shift = [0, 0] if i == 0 else [1.5, -1.0]
        f = {}
        for n, c in canals.items():
            p = project(c, a)[np.linspace(0, len(c) - 1, 25).round().astype(int)]
            p = p + rng.normal(0, 0.03, p.shape)
            rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            f[n] = s * p @ rot.T + shift
        films.append(f)
    res, poses = reconstruct_tooth(films, angles)
    for n, c in canals.items():
        assert measure(res[n].points).length_mm == pytest.approx(measure(c).length_mm, abs=0.3)
    # film 2 was turned -5 degrees, so the correction applied is +5
    assert poses[1]["rotation_deg"] == pytest.approx(5, abs=1)
