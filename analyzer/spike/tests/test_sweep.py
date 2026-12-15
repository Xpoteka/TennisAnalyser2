import json

import pytest

import ball_run
import pose_run
import sweep


def manifest(tmp_path, clips):
    for c in clips:
        (tmp_path / c["file"]).write_text("")
    (tmp_path / "samples.json").write_text(json.dumps({"clips": clips}))


CLIPS = [
    {"file": "a.mp4", "ball_run": True, "ball_label_frames": [100, 599]},
    {"file": "b.mp4", "ball_run": False, "ball_label_frames": [0, 499]},
]


def test_every_combo_is_valid():
    for model, size, runtime in sweep.POSE_COMBOS:
        pose_run.validate(pose_run.RunConfig(None, model, size, runtime, 1280, 1, None, None, None))
    for model, runtime, width, precision in sweep.BALL_COMBOS:
        ball_run.validate(ball_run.BallConfig(None, model, runtime, width, precision, 0, 500, None, None))


def test_cpu_baseline_is_included():
    assert any(r == "cpu" for *_, r in sweep.POSE_COMBOS)
    assert any(c[1] == "cpu" for c in sweep.BALL_COMBOS)


def test_plan_covers_labels_speed_and_ball_ranges(tmp_path):
    manifest(tmp_path, CLIPS)
    jobs = sweep.plan(tmp_path, sweep.load_manifest(tmp_path), tmp_path / "out", tmp_path / "models")
    groups = [j.group for j in jobs]
    assert groups.count("pose-labels") == 2 * len(sweep.POSE_COMBOS)
    assert groups.count("pose-speed") == len(sweep.POSE_COMBOS)
    assert groups.count("ball") == len(sweep.BALL_COMBOS)  # only the clip marked as ball run
    ball = next(j for j in jobs if j.group == "ball")
    assert ".f100." in ball.run_name
    speed = next(j for j in jobs if j.group == "pose-speed")
    assert speed.out_dir == tmp_path / "out" / "pose" / "speed"


def test_ball_runs_cover_exactly_the_labeled_range(tmp_path):
    manifest(tmp_path, CLIPS)
    jobs = [j for j in sweep.plan(tmp_path, sweep.load_manifest(tmp_path), tmp_path, tmp_path) if j.group == "ball"]
    argv = jobs[0].argv
    assert argv[0] == "ball_run.py"
    assert argv[argv.index("--start-frame") + 1] == "100"
    assert argv[argv.index("--max-frames") + 1] == "500"


def test_job_argv_parses_to_the_planned_config(tmp_path):
    manifest(tmp_path, CLIPS)
    for job in sweep.plan(tmp_path, sweep.load_manifest(tmp_path), tmp_path / "out", tmp_path / "m"):
        module = pose_run if job.argv[0] == "pose_run.py" else ball_run
        assert module.parse_args(list(job.argv[1:])).run_name == job.run_name


def test_missing_clip_is_reported(tmp_path):
    (tmp_path / "samples.json").write_text(json.dumps({"clips": [{"file": "gone.mp4"}]}))
    with pytest.raises(FileNotFoundError, match="gone.mp4"):
        sweep.load_manifest(tmp_path)
    assert sweep.main(["--samples", str(tmp_path)]) == 2


def test_sweep_keeps_going_after_a_failure(tmp_path, monkeypatch):
    manifest(tmp_path, CLIPS)
    out = tmp_path / "out"

    def fake_runner(argv):
        cfg = pose_run.parse_args(list(argv[1:]))
        if cfg.runtime == "cpu":
            return 1, "Traceback ...\nRuntimeError: no CPU plugin"
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        (cfg.out_dir / f"{cfg.run_name}.timing.json").write_text(json.dumps({"e2e_fps": 9.0, "infer_ms": 50}))
        return 0, ""

    monkeypatch.setattr(sweep, "run_subprocess", fake_runner)
    code = sweep.main(["--samples", str(tmp_path), "--out-dir", str(out), "--only", "pose-speed"])
    results = json.loads((out / "sweep.json").read_text())
    assert code == 1
    assert len(results) == len(sweep.POSE_COMBOS)
    failed = [r for r in results if not r["ok"]]
    assert len(failed) == 2 and "no CPU plugin" in failed[0]["error"]
    assert results[0]["e2e_fps"] == 9.0


def test_a_run_without_timing_file_counts_as_failed(tmp_path):
    job = sweep.Job("ball", "x", tmp_path, ("ball_run.py",))
    [result] = sweep.execute([job], runner=lambda argv: (0, ""))
    assert not result["ok"]
