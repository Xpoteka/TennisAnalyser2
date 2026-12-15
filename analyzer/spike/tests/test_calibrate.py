import json

import cv2
import numpy as np
import pytest

import calibrate
from court import LINES, POINTS
from keypoints import load_points, refine


def test_court_geometry():
    assert len(POINTS) == 16
    assert POINTS["near_base_left_double"] == (-5.485, -11.885, 0)
    assert POINTS["far_base_right_double"] == (5.485, 11.885, 0)
    assert POINTS["near_service_centre"] == (0, -6.4, 0)
    assert POINTS["far_service_right"] == (4.115, 6.4, 0)
    for side, sign in [("left", -1), ("right", 1)]:
        top = POINTS[f"post_{side}"]
        assert top == pytest.approx((sign * 6.399, 0, 1.07))
        assert ((top[0], 0, 0), top) in LINES
    assert all(z == 0 for name, (_, _, z) in POINTS.items() if not name.startswith("post"))


def test_refine_slanted_outer_edges():
    # Supersample two painted lines crossing at non-integral pixel coordinates.
    y, x = np.mgrid[:1200, :1200] / 10 - 0.45
    x -= 54.25
    y -= 67.65
    paint = ((0 < x - .2*y) & (x - .2*y < 5)) | ((0 < y + .3*x) & (y + .3*x < 5))
    image = (paint.reshape(120, 10, 120, 10).mean(axis=(1, 3)) * 230).astype(np.uint8)
    point = refine(image, [[44, 10, 52, 48, 1], [68, 62, 108, 50, 1]])
    assert point["xy"] == pytest.approx([54.25, 67.65], abs=0.15)
    assert max(point["strip_rms_px"]) < 0.2


def test_cap_and_centre_refinement():
    image = np.zeros((100, 100), np.uint8)
    image[21:90, 42:57] = 230
    cap = refine(image, [[44, 20, 55, 21, 1], [40, 30, 41, 60, 1], [58, 30, 57, 60, -1]])
    assert cap["xy"] == pytest.approx([49, 20.5])
    image[50:54, :] = 255
    centre = refine(image, [[10, 51, 30, 51, 0], [43, 60, 42, 80, 1]])
    assert centre["xy"] == pytest.approx([41.5, 51.5])


def test_no_guess_for_blank_or_parallel_strips():
    image = np.zeros((100, 100), np.uint8)
    strips = [[10, 21, 30, 21, 1], [55, 21, 80, 21, 1]]
    with pytest.raises(ValueError, match="contrast"):
        refine(image, strips)
    image[20:24, :] = 230
    with pytest.raises(ValueError, match="parallel"):
        refine(image, strips)


def test_load_points(tmp_path):
    path = tmp_path / "A.json"
    record = {"size": [3840, 2160], "points": {"post_left": {"xy": [100, 300.5], "method": "click"}}}
    path.write_text(json.dumps(record))
    assert load_points(path) == record
    for name, xy in [("bad", [1, 2]), ("post_left", [3840, 100]), ("post_left", [0, np.nan])]:
        record["points"] = {name: {"xy": xy, "method": "click"}}
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="Invalid keypoint"):
            load_points(path)


SIZE = (3840, 2160)
K = np.array([[2100., 0, 1910], [0, 2100, 1110], [0, 0, 1]])
DIST = np.array([-.12, .035, 0, 0, 0])
CENTRES = np.array([[2., -19, 3.5], [-6, -18, 1.4]])


def view(centre, names=POINTS, camera=(K, DIST)):
    forward = -centre / np.linalg.norm(centre)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    xyz = np.array([POINTS[n] for n in names], float)
    uv = cv2.projectPoints(xyz, rotation, -rotation @ centre, *camera)[0].reshape(-1, 2)
    return xyz, uv


def test_round_trip_with_partial_view():
    partial = [n for n in POINTS if n.startswith("near") or n == "post_right"]
    views = [view(CENTRES[0]), view(CENTRES[1], partial)]
    report = calibrate.calibrate(views, SIZE)
    np.testing.assert_allclose(report["K"], K, atol=1e-5)
    np.testing.assert_allclose(report["distortion"], DIST, atol=1e-6)
    for setup, centre in zip(report["setups"], CENTRES):
        assert setup["position_m"] == pytest.approx(centre, abs=1e-6)
        assert setup["max_px"] < 1e-6
        assert setup["passes_4k"]
    assert report["degrees_of_freedom"] == 2 * (16 + 8) - 17
    with pytest.raises(ValueError, match="both posts"):
        calibrate.calibrate(views[1:], SIZE)


def test_fixed_intrinsics_with_tangential_distortion():
    camera = K.copy(), np.array([-.1, .02, .003, -.004, .01])
    camera[0][1, 1] = 2110.
    ground = [n for n, p in POINTS.items() if p[2] == 0]
    report = calibrate.calibrate([view(CENTRES[0], ground, camera)], SIZE, fixed=camera)
    assert report["intrinsics_std"] is None
    assert report["setups"][0]["position_m"] == pytest.approx(CENTRES[0])
    assert report["setups"][0]["max_px"] < 1e-6


def test_noise_and_gate():
    rng = np.random.default_rng(3)
    views = [view(c) for c in CENTRES]
    for _, uv in views:
        uv += rng.normal(0, 6, uv.shape)
    report = calibrate.calibrate(views, SIZE)
    assert report["intrinsics_std"]["f_px"] > 0
    assert report["noise_std_px"] > 0
    assert all(s["height_std_m"] > 0 for s in report["setups"])
    assert not report["setups"][0]["passes_4k"]


def test_run_from_clicks_checks_pts_and_draws_overlay(tmp_path, monkeypatch):
    _, uv = view(CENTRES[0])
    record = {"setup": "X", "video": "clip.mp4", "seek_ms": 50, "pts_from_start_ms": 57.3,
              "size": SIZE, "points": {n: {"xy": xy.tolist(), "method": "click"}
                                       for n, xy in zip(POINTS, uv)}}
    (tmp_path / "X.json").write_text(json.dumps(record))
    (tmp_path / "samples.json").write_text(json.dumps({"clips": [{"setup": "X", "file": "clip.mp4"}]}))

    def frame(path, seek_ms):
        assert seek_ms == 50
        return np.zeros((2160, 3840, 3), np.uint8), 57.3

    monkeypatch.setattr(calibrate, "frame", frame)
    out = tmp_path / "out"
    calibrate.run(tmp_path, out, points_dir=tmp_path)
    image = cv2.imread(str(out / "X.png"))
    assert image.shape == (1080, 1920, 3) and image.any()
    report = json.loads((out / "results.json").read_text())
    assert report["setups"]["X"]["error_px"].keys() == POINTS.keys()
    record["pts_from_start_ms"] = 60
    (tmp_path / "X.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Frame mismatch"):
        calibrate.run(tmp_path, out, points_dir=tmp_path)



def test_leave_one_out_is_near_zero_for_exact_points():
    views = [view(c) for c in CENTRES]
    for setup in calibrate.leave_one_out(views, SIZE):
        assert setup["loo_median_px"] < 1e-3
        assert len(setup["loo_error_px"]) == len(POINTS)


def test_leave_one_out_exceeds_in_sample_error_with_noise():
    rng = np.random.default_rng(0)
    views = [view(c) for c in CENTRES]
    for _, uv in views:
        uv += rng.normal(0, 2, uv.shape)
    fit = calibrate.calibrate(views, SIZE)
    for in_sample, held_out in zip(fit["setups"], calibrate.leave_one_out(views, SIZE)):
        assert held_out["loo_median_px"] > in_sample["median_px"]
