"""Phase 0, step 5: benchmark sweep over the sample clips, with a CPU baseline.

    python sweep.py --samples /work/samples --out-dir /work/out --models-dir /work/models

Reads `samples.json` (written with the clips, see LABELING.md) and runs, one after the other:

  pose-labels   every pose candidate on each clip's labeled frames (stride 60 from frame 0), so
                step 6 can score them against the labels without another run
  pose-speed    every pose candidate on 600 consecutive frames of the first clip (throughput)
  ball          every ball candidate on each ball clip's labeled 500-frame range

Each group includes the CPU baseline (OpenVINO on the CPU). Outputs go to <out-dir>/pose (speed runs in
pose/speed) and <out-dir>/ball; <out-dir>/sweep.json lists every run with its FPS or its error.
A failing run is recorded and the sweep continues.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import ball_run
import pose_run

POSE_LABEL_STRIDE = 60
POSE_SPEED_FRAMES = 600

# (model, size, runtime)
POSE_COMBOS = [
    ("yolo11-pose", "m", "xpu"),
    ("yolo11-pose", "m", "openvino"),
    ("yolo11-pose", "x", "xpu"),
    ("yolo11-pose", "x", "openvino"),
    ("rtmpose", "m", "openvino"),
    ("rtmpose", "x", "openvino"),
    # CPU baseline
    ("yolo11-pose", "m", "cpu"),
    ("rtmpose", "m", "cpu"),
]

# (model, runtime, input width, precision)
BALL_COMBOS = [
    ("wasb", "xpu", 512, "fp32"),
    ("wasb", "openvino", 512, "fp32"),
    ("wasb", "openvino", 512, "fp16"),
    ("wasb", "openvino", 1024, "fp32"),
    ("tracknetv2", "xpu", 512, "fp32"),
    ("tracknetv2", "openvino", 512, "fp32"),
    ("yolo-ball", "openvino", 512, "fp32"),
    # CPU baseline
    ("wasb", "cpu", 512, "fp32"),
]


@dataclass(frozen=True)
class Job:
    group: str
    run_name: str
    out_dir: Path
    start: Callable[[], Any]


def load_manifest(samples: Path) -> list[dict[str, Any]]:
    path = samples / "samples.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: the sweep needs the clip manifest")
    clips = json.loads(path.read_text())["clips"]
    for clip in clips:
        if not (samples / clip["file"]).is_file():
            raise FileNotFoundError(f"clip listed in samples.json is missing: {clip['file']}")
    return clips


def plan(samples: Path, clips: list[dict[str, Any]], out_dir: Path, models_dir: Path) -> list[Job]:
    pose_out, ball_out = out_dir / "pose", out_dir / "ball"
    jobs: list[Job] = []

    def pose_job(group: str, video: Path, model: str, size: str, runtime: str, stride: int,
                 max_frames: int | None) -> None:
        # Speed runs share run names with label runs, so they get their own folder.
        out = pose_out if group == "pose-labels" else pose_out / "speed"
        cfg = pose_run.RunConfig(video, model, size, runtime, 1280, stride, max_frames, out, models_dir)
        jobs.append(Job(group, cfg.run_name, out, lambda c=cfg: pose_run.run(c)))

    for clip in clips:
        for model, size, runtime in POSE_COMBOS:
            pose_job("pose-labels", samples / clip["file"], model, size, runtime, POSE_LABEL_STRIDE, None)
    first = samples / clips[0]["file"]
    for model, size, runtime in POSE_COMBOS:
        pose_job("pose-speed", first, model, size, runtime, 1, POSE_SPEED_FRAMES)

    for clip in clips:
        if not clip.get("ball_run"):
            continue
        start, end = clip["ball_label_frames"]
        for model, runtime, width, precision in BALL_COMBOS:
            cfg = ball_run.BallConfig(samples / clip["file"], model, runtime, width, precision, start,
                                      end - start + 1, ball_out, models_dir)
            jobs.append(Job("ball", cfg.run_name, ball_out, lambda c=cfg: ball_run.run(c)))
    return jobs


def timing_file(job: Job) -> Path:
    return job.out_dir / f"{job.run_name}.timing.json"


def execute(jobs: list[Job]) -> list[dict[str, Any]]:
    results = []
    for i, job in enumerate(jobs, 1):
        print(f"== [{i}/{len(jobs)}] {job.group}: {job.run_name}", flush=True)
        try:
            job.start()
            timing = json.loads(timing_file(job).read_text())
            results.append({"group": job.group, "run": job.run_name, "ok": True,
                            "e2e_fps": timing.get("e2e_fps"), "infer_ms": timing.get("infer_ms"),
                            "first_frame_ms": timing.get("first_frame_ms", timing.get("first_window_ms"))})
        except Exception as exc:  # keep going: one broken combination must not hide the rest
            traceback.print_exc()
            results.append({"group": job.group, "run": job.run_name, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}"})
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--samples", type=Path, default=Path("samples"))
    p.add_argument("--out-dir", type=Path, default=Path("out"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--only", choices=("pose-labels", "pose-speed", "ball"), action="append",
                   help="run only these groups (repeatable)")
    a = p.parse_args(argv)

    try:
        clips = load_manifest(a.samples)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jobs = [j for j in plan(a.samples, clips, a.out_dir, a.models_dir) if not a.only or j.group in a.only]
    results = execute(jobs)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "sweep.json").write_text(json.dumps(results, indent=2))
    failed = [r["run"] for r in results if not r["ok"]]
    print(f"{len(results) - len(failed)}/{len(results)} runs ok" + (f"; failed: {failed}" if failed else ""))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
