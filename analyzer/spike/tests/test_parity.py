import json

import parity


def kp(x, y, s=0.9):
    return [x, y, s]


def player(box, offset=0.0, score=0.9):
    return {"box": box, "box_score_raw": 0.9,
            "keypoints": [kp(box[0] + i + offset, box[1] + i, score) for i in range(17)]}


def write_run(path, meta, records):
    with path.open("w") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")


def pose_meta(runtime, run):
    return {"run": run, "video": "clip.mp4", "model": "yolo11-pose", "size": "x", "runtime": runtime,
            "device": runtime, "imgsz": 1280, "stride": 60, "versions": {runtime: "1"}}


def ball_meta(runtime, run, precision="fp32"):
    return {"run": run, "video": "clip.mp4", "model": "wasb", "runtime": runtime, "device": runtime,
            "precision": precision, "input": [512, 288], "start_frame": 100, "versions": {}}


def test_percentile_interpolates():
    assert parity.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert parity.percentile([], 0.5) is None


def test_players_are_matched_by_box_not_by_order():
    a, b = player([0, 0, 10, 10]), player([100, 100, 120, 130])
    pairs = parity.match_players([a, b], [b, a])
    assert {id(x) for x, y in pairs if x is y} == {id(a), id(b)}


def test_pose_distance_and_unmatched_players():
    ref = {0: {"players": [player([0, 0, 10, 10]), player([50, 50, 60, 60])]}}
    other = {0: {"players": [player([0, 0, 10, 10], offset=3.0)]}}  # second player missing
    m = parity.compare_pose(ref, other)
    assert m["median_px"] == 3.0
    assert m["matched"] == 0.5


def test_low_score_and_null_keypoints_are_skipped():
    p_ref, p_low = player([0, 0, 10, 10]), player([0, 0, 10, 10], offset=50.0, score=0.1)
    p_low["keypoints"][0] = [None, None, None]
    m = parity.compare_pose({0: {"players": [p_ref]}}, {0: {"players": [p_low]}})
    assert m["keypoints"] == 0 and m["median_px"] is None


def test_ball_agreement_counts_missing_ball_on_one_side():
    ball = lambda x: {"x": x, "y": 0.0, "score_raw": 1, "peak": 1}
    ref = {1: {"ball": ball(10.0)}, 2: {"ball": None}, 3: {"ball": ball(0.0)}, 4: {"ball": None}}
    other = {1: {"ball": ball(11.0)}, 2: {"ball": None}, 3: {"ball": None}, 4: {"ball": ball(5.0)}}
    m = parity.compare_ball(ref, other)
    assert m["agreement"] == 0.5
    assert m["median_px"] == 1.0


def test_gate():
    assert parity.passes("pose", {"frames": 5, "matched": 1.0, "median_px": 0.5, "p95_px": 3.0})
    assert not parity.passes("pose", {"frames": 5, "matched": 1.0, "median_px": 2.0, "p95_px": 3.0})
    assert not parity.passes("ball", {"frames": 5, "agreement": 0.9, "p95_px": 0.5})
    assert parity.passes("pose", {"frames": 0}) is None


def test_main_pairs_runtimes_and_writes_report(tmp_path):
    (tmp_path / "pose").mkdir()
    (tmp_path / "ball").mkdir()
    frames = [{"frame": 0, "players": [player([0, 0, 10, 10])]}]
    write_run(tmp_path / "pose" / "a.jsonl", pose_meta("xpu", "a"), frames)
    write_run(tmp_path / "pose" / "b.jsonl", pose_meta("openvino", "b"), frames)
    write_run(tmp_path / "pose" / "c.jsonl", pose_meta("cpu", "c"), frames)
    balls = [{"frame": 100, "ball": None}]
    write_run(tmp_path / "ball" / "d.jsonl", ball_meta("xpu", "d"), balls)
    write_run(tmp_path / "ball" / "e.jsonl", ball_meta("openvino", "e", "fp16"), balls)  # different precision: no pair

    assert parity.main(["--out-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "parity.json").read_text())
    assert [(r["reference"], r["other"]) for r in report["pairs"]] == [("a", "b"), ("a", "c")]
