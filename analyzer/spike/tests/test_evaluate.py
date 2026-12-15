import json

import pytest

import evaluate


def write_run(path, records, meta=None):
    with path.open("w") as f:
        f.write(json.dumps({"meta": meta or {}}) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")


def skeleton(x, y, h, dx=0.0, score=0.9):
    """17 keypoints spread over a box of height h; dx shifts every point."""
    return [[x + (i % 3) * h / 4 + dx, y + i * h / 16, score] for i in range(17)]


def label(x, y, h):
    return [[px, py, "visible"] for px, py, _ in skeleton(x, y, h)]


# --- calibration -----------------------------------------------------------------------------

def test_isotonic_is_monotone_and_matches_block_rates():
    iso = evaluate.Isotonic([0.1, 0.2, 0.3, 0.4, 0.8, 0.9], [0, 1, 0, 1, 1, 1])
    values = [iso(s) for s in (0.0, 0.1, 0.25, 0.35, 0.6, 0.9, 2.0)]
    assert values == sorted(values)
    assert iso(0.9) == 1.0
    assert iso(0.1) == 0.0
    assert iso(0.2) == pytest.approx(0.5)


def test_isotonic_gap_takes_the_block_above_only_at_its_scores():
    iso = evaluate.Isotonic([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert iso(0.5) == 1.0  # a score between blocks belongs to the next block's range
    assert iso(0.05) == 0.0


def test_isotonic_empty_gives_zero():
    assert evaluate.Isotonic([], [])(0.7) == 0.0


def test_reliability_bins_and_ece():
    curve = evaluate.reliability([0.05, 0.15, 0.95, 1.0], [False, True, True, True])
    assert [b["n"] for b in curve] == [1, 1, 2]
    assert curve[-1]["share_correct"] == 1.0
    assert evaluate.ece(curve) == pytest.approx((0.05 + 0.85 + 2 * 0.025) / 4)


def test_coverage_counts_items_and_shown_precision():
    cov = evaluate.coverage([0.99, 0.97, 0.5, 0.96], [True, False, True, True], [True, True, True, False])
    assert cov["coverage"] == pytest.approx(2 / 3)
    assert cov["precision"] == pytest.approx(2 / 3)
    assert cov["shown"] == 3


def test_oracle_coverage_stops_where_precision_drops():
    scores = [0.9, 0.8, 0.7, 0.6]
    correct = [True, True, False, False]
    assert evaluate.oracle_coverage(scores, correct, [True] * 4) == 0.5


# --- ball ------------------------------------------------------------------------------------

def ball_label():
    return {"clip": "c", "frames": [100, 103], "balls": [{"frame": 100, "x": 10, "y": 10},
                                                        {"frame": 101, "x": 20, "y": 10},
                                                        {"frame": 102, "x": 30, "y": 10}]}


def test_ball_frames_scores_hits_misses_and_invented():
    run = {100: {"ball": {"x": 12, "y": 10, "peak": 0.9}},
           101: {"ball": {"x": 60, "y": 10, "peak": 0.6}},
           103: {"ball": {"x": 5, "y": 5, "peak": 0.7}}}
    rows = evaluate.ball_frames(ball_label(), run, radius=12)
    c = evaluate.ball_counts(rows)
    assert (c["tp"], c["predictions"], c["visible"], c["wrong_spot"]) == (1, 3, 3, 1)
    assert c["precision"] == pytest.approx(1 / 3)
    assert c["recall"] == pytest.approx(1 / 3)
    assert c["invented_raw"] == 1.0
    assert [r["score"] for r in rows] == [0.9, 0.6, None, 0.7]


def test_ball_halves_alternate_in_blocks():
    assert evaluate.ball_block_half(100, 100) == "calib"
    assert evaluate.ball_block_half(149, 100) == "calib"
    assert evaluate.ball_block_half(150, 100) == "test"
    assert evaluate.ball_block_half(200, 100) == "calib"


def test_evaluate_ball_shows_only_well_calibrated_scores():
    lab = {"clip": "c", "frames": [0, 399], "balls": [{"frame": f, "x": 100, "y": 100} for f in range(400)]}
    # High peaks are always right, low peaks always wrong, in both halves.
    run = {f: {"ball": {"x": 100 if f % 2 else 500, "y": 100, "peak": 0.95 if f % 2 else 0.6}} for f in range(400)}
    res = evaluate.evaluate_ball(evaluate.ball_frames(lab, run, 12))
    assert res["coverage_at_095"]["coverage"] == pytest.approx(0.5)
    assert res["coverage_at_095"]["precision"] == 1.0
    assert res["oracle_coverage"] == pytest.approx(0.5)


# --- pose ------------------------------------------------------------------------------------

def test_label_size_ignores_outside_points():
    kps = label(0, 0, 160) + []
    kps[0] = [None, None, "outside"]
    assert evaluate.label_size(kps) == pytest.approx(160 - 10)


def test_players_matched_by_keypoints_not_order():
    near, far = label(0, 0, 160), label(1000, 0, 40)
    preds = [{"keypoints": skeleton(1000, 0, 40)}, {"keypoints": skeleton(0, 0, 160)}]
    assert evaluate.match_players([near, far], preds) == [preds[1], preds[0]]


def test_far_prediction_is_not_matched_to_a_distant_label():
    assert evaluate.match_players([label(0, 0, 40)], [{"keypoints": skeleton(2000, 0, 40)}]) == [None]


def test_pose_rows_split_near_far_and_count_missed():
    lab = {"clip": "c", "frames": [0, 60], "players": [
        {"frame": 0, "keypoints": label(0, 0, 160)}, {"frame": 0, "keypoints": label(1000, 0, 40)},
        {"frame": 60, "keypoints": label(0, 0, 160)}]}
    run = {0: {"players": [{"keypoints": skeleton(0, 0, 160, dx=8)}]},  # far player missed
           60: {"players": [{"keypoints": skeleton(0, 0, 160, dx=20)}]}}
    rows = evaluate.pose_rows(lab, run)
    near = [r for r in rows if r["who"] == "near"]
    far = [r for r in rows if r["who"] == "far"]
    assert len(near) == 34 and len(far) == 17
    assert {r["half"] for r in near} == {"calib", "test"}
    assert evaluate.pck([r for r in near if r["frame"] == 0], 0.1) == 1.0  # 8 px < 16 px
    assert evaluate.pck([r for r in near if r["frame"] == 60], 0.1) == 0.0  # 20 px > 16 px
    assert evaluate.pck(far, 0.1) == 0.0
    res = evaluate.evaluate_pose(rows)
    assert res["far"]["missed_players"] == 1
    assert res["near"]["arms"]["pck@0.1"] == pytest.approx(0.5)


def test_jitter_separates_standing_and_moving_and_near_far():
    frames = {}
    for f in range(30):
        wobble = 2.0 if f % 2 else -2.0
        near = skeleton(0, 0, 160, dx=wobble)
        far = skeleton(1000 + 10 * f, 0, 40)  # walking smoothly: no jitter, not standing
        frames[f] = {"players": [{"box": [0, 0, 100, 160], "keypoints": near},
                                 {"box": [1000 + 10 * f, 0, 1025 + 10 * f, 40], "keypoints": far}]}
    j = evaluate.jitter(frames, window=15)
    assert j["near"]["standing"]["windows"] == 2
    assert j["near"]["standing"]["rms_pct_of_size"] == pytest.approx(4 / 160 * 100)
    assert j["far"]["standing"]["windows"] == 0
    assert j["far"]["all"]["rms_pct_of_size"] == pytest.approx(0.0)


# --- end to end ------------------------------------------------------------------------------

def test_main_writes_results_and_plots(tmp_path):
    labels, out, res = tmp_path / "labels", tmp_path / "out", tmp_path / "res"
    for d in (labels, out / "ball", out / "pose", out / "pose-speed"):
        d.mkdir(parents=True)
    (labels / "clip.ball.json").write_text(json.dumps(
        {"clip": "clip", "frames": [0, 199], "balls": [{"frame": f, "x": 50, "y": 50} for f in range(200)]}))
    write_run(out / "ball" / "clip.f0.wasb.xpu.512.fp32.jsonl",
              [{"frame": f, "ball": {"x": 50, "y": 50, "peak": 0.9}} for f in range(200)])
    (labels / "clip.pose.json").write_text(json.dumps(
        {"clip": "clip", "frames": [0, 60], "players": [{"frame": f, "keypoints": label(0, 0, 160)} for f in (0, 60)]}))
    pose = [{"frame": f, "players": [{"box": [0, 0, 100, 160], "keypoints": skeleton(0, 0, 160)}]} for f in (0, 60)]
    write_run(out / "pose" / "clip.rtmpose-m.openvino.1280.jsonl", pose)
    write_run(out / "pose-speed" / "clip.rtmpose-m.openvino.1280.jsonl",
              [{"frame": f, "players": pose[0]["players"]} for f in range(30)])
    assert evaluate.main(["--labels", str(labels), "--out-dir", str(out), "--results", str(res)]) == 0
    r = json.loads((res / "results.json").read_text())
    assert r["ball"]["wasb.xpu.512.fp32"]["r12"]["all"]["recall"] == 1.0
    assert r["pose"]["rtmpose-m.openvino"]["near"]["pck@0.1"] == 1.0
    assert r["jitter"]["rtmpose-m.openvino"]["near"]["standing"]["windows"] == 2
    assert (res / "reliability_ball_wasb.xpu.512.fp32.png").exists()
    assert (res / "reliability_pose_rtmpose-m.openvino.png").exists()
