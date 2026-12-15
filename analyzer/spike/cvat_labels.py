"""Phase 0, label hand-off: set up the CVAT tasks for LABELING.md and export the finished labels.

    python cvat_labels.py setup  --samples samples/samples.json
    python cvat_labels.py export --out-dir labels/

`setup` creates one project ("Tennis spike labels", labels `ball` and `player`) and, per clip in
samples.json, a "<clip> ball" task over ball_label_frames and a "<clip> pose" task over
pose_label_frames. The video comes from CVAT's share folder (the samples folder, mounted read-only).
CVAT numbers a task's frames 0, 1, 2, ...; the video frame is start_frame + task_frame * step.

`export` reads every task whose jobs are all `completed` and writes, with video frame numbers:

  <clip>.ball.json  {"clip", "frames": [first, last], "balls": [{"frame", "x", "y"}]}
                    every frame in [first, last] was looked at; no entry = no ball visible
  <clip>.pose.json  {"clip", "keypoints": [17 COCO names], "frames": [...],
                     "players": [{"frame", "keypoints": [[x, y, state], ...]}]}
                    state is visible | occluded | outside; outside has x = y = null

Login: --user (default tennis) and the password in --password-file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT = "Tennis spike labels"
KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
# Template layout (0-100 box), front view: the player's left is on the image's right.
LAYOUT = [
    (50, 10), (53, 8), (47, 8), (56, 10), (44, 10), (62, 25), (38, 25), (68, 40), (32, 40),
    (72, 55), (28, 55), (58, 55), (42, 55), (60, 72), (40, 72), (61, 90), (39, 90),
]
# COCO skeleton, 1-based keypoint numbers.
EDGES = [
    (16, 14), (14, 12), (17, 15), (15, 13), (12, 13), (6, 12), (7, 13), (6, 7), (6, 8), (7, 9),
    (8, 10), (9, 11), (2, 3), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7),
]


def skeleton_svg() -> str:
    lines = "".join(
        f'<line x1="{LAYOUT[a - 1][0]}" y1="{LAYOUT[a - 1][1]}" x2="{LAYOUT[b - 1][0]}" '
        f'y2="{LAYOUT[b - 1][1]}" stroke="black" data-type="edge" data-node-from="{a}" '
        f'data-node-to="{b}"></line>'
        for a, b in EDGES
    )
    nodes = "".join(
        f'<circle r="0.75" cx="{x}" cy="{y}" stroke="black" fill="#b3b3b3" '
        f'data-type="element node" data-element-id="{i}" data-node-id="{i}" '
        f'data-label-name="{name}"></circle>'
        for i, (name, (x, y)) in enumerate(zip(KEYPOINTS, LAYOUT), 1)
    )
    return lines + nodes


def project_labels() -> list[dict[str, Any]]:
    return [
        {"name": "ball", "type": "points", "color": "#ffea00", "attributes": []},
        {
            "name": "player", "type": "skeleton", "color": "#00c8ff", "attributes": [],
            "svg": skeleton_svg(),
            "sublabels": [{"name": n, "type": "points", "attributes": []} for n in KEYPOINTS],
        },
    ]


def task_specs(samples: dict[str, Any]) -> list[dict[str, Any]]:
    """One ball task (if the clip has a ball range) and one pose task per clip."""
    specs = []
    for clip in samples["clips"]:
        stem = Path(clip["file"]).stem
        if clip.get("ball_label_frames"):
            first, last = clip["ball_label_frames"]
            specs.append({"name": f"{stem} ball", "file": clip["file"],
                          "start_frame": first, "stop_frame": last})
        frames = clip["pose_label_frames"]
        steps = {b - a for a, b in zip(frames, frames[1:])}
        if len(steps) > 1:
            raise ValueError(f"{stem}: pose frames are not evenly spaced")
        spec = {"name": f"{stem} pose", "file": clip["file"],
                "start_frame": frames[0], "stop_frame": frames[-1]}
        if steps:
            spec["frame_filter"] = f"step={steps.pop()}"
        specs.append(spec)
    return specs


def parse_task_name(name: str) -> tuple[str, str] | None:
    clip, _, kind = name.rpartition(" ")
    return (clip, kind) if clip and kind in ("ball", "pose") else None


def frame_step(frame_filter: str) -> int:
    return int(frame_filter.split("=", 1)[1]) if frame_filter.startswith("step=") else 1


def video_frame(task_frame: int, start: int, step: int) -> int:
    return start + task_frame * step


def ball_labels(clip: str, meta: dict[str, Any], shapes: list[dict], labels: dict[int, str],
                warn=print) -> dict[str, Any]:
    start, step = meta["start_frame"], frame_step(meta["frame_filter"])
    by_frame: dict[int, dict[str, Any]] = {}
    for s in shapes:
        if labels.get(s["label_id"]) != "ball" or s["type"] != "points" or s.get("outside"):
            continue
        frame = video_frame(s["frame"], start, step)
        if frame in by_frame or len(s["points"]) != 2:
            warn(f"{clip}: frame {frame} has more than one ball point; kept the first")
        if frame not in by_frame:
            by_frame[frame] = {"frame": frame, "x": s["points"][0], "y": s["points"][1]}
    return {"clip": clip, "frames": [start, meta["stop_frame"]],
            "balls": [by_frame[f] for f in sorted(by_frame)]}


def keypoint_state(element: dict[str, Any] | None) -> list[Any]:
    if element is None or element.get("outside"):
        return [None, None, "outside"]
    x, y = element["points"][:2]
    return [x, y, "occluded" if element.get("occluded") else "visible"]


def pose_labels(clip: str, meta: dict[str, Any], shapes: list[dict],
                labels: dict[int, str]) -> dict[str, Any]:
    start, step = meta["start_frame"], frame_step(meta["frame_filter"])
    frames = list(range(start, meta["stop_frame"] + 1, step))
    players = []
    for s in sorted(shapes, key=lambda s: s["frame"]):
        if labels.get(s["label_id"]) != "player" or s["type"] != "skeleton":
            continue
        elements = {labels.get(e["label_id"]): e for e in s["elements"]}
        players.append({"frame": video_frame(s["frame"], start, step),
                        "keypoints": [keypoint_state(elements.get(k)) for k in KEYPOINTS]})
    return {"clip": clip, "keypoints": KEYPOINTS, "frames": frames, "players": players}


class Cvat:
    def __init__(self, url: str, user: str, password: str):
        self.url = url.rstrip("/")
        self.token = None
        self.token = self.call("POST", "/api/auth/login", {"username": user, "password": password})["key"]

    def call(self, method: str, path: str, body: Any = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data, headers, method=method)
        try:
            with urllib.request.urlopen(req) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path}: HTTP {e.code} {e.read()[:300]!r}") from None
        return json.loads(raw) if raw else None

    def all(self, path: str) -> list[dict[str, Any]]:
        out, page = [], self.call("GET", path + ("&" if "?" in path else "?") + "page_size=100")
        while True:
            out += page["results"]
            if not page.get("next"):
                return out
            page = self.call("GET", page["next"].replace(self.url, "", 1))

    def wait(self, rq_id: str) -> dict[str, Any]:
        while (r := self.call("GET", f"/api/requests/{rq_id}"))["status"] not in ("finished", "failed"):
            time.sleep(3)
        return r


def setup(cvat: Cvat, samples: dict[str, Any], image_quality: int) -> None:
    if any(p["name"] == PROJECT for p in cvat.all("/api/projects?")):
        raise SystemExit(f"project {PROJECT!r} already exists")
    project = cvat.call("POST", "/api/projects", {"name": PROJECT, "labels": project_labels()})
    for spec in task_specs(samples):
        task = cvat.call("POST", "/api/tasks", {"name": spec["name"], "project_id": project["id"]})
        # use_zip_chunks: full-resolution JPEGs. Without it CVAT shows a 960x540 H.264 preview in
        # which a small ball can stay frozen for several frames.
        data = {"server_files": [spec["file"]], "image_quality": image_quality, "use_cache": True,
                "use_zip_chunks": True,
                **{k: spec[k] for k in ("start_frame", "stop_frame", "frame_filter") if k in spec}}
        result = cvat.wait(cvat.call("POST", f"/api/tasks/{task['id']}/data", data)["rq_id"])
        print(task["id"], spec["name"], result["status"], result.get("message") or "")


def export(cvat: Cvat, out_dir: Path, partial: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    project = next((p for p in cvat.all("/api/projects?") if p["name"] == PROJECT), None)
    if project is None:
        raise SystemExit(f"project {PROJECT!r} not found")
    labels: dict[int, str] = {}
    for label in cvat.all(f"/api/labels?project_id={project['id']}"):
        labels[label["id"]] = label["name"]
        labels.update({s["id"]: s["name"] for s in label.get("sublabels", [])})
    written = 0
    for task in cvat.all(f"/api/tasks?project_id={project['id']}"):
        parsed = parse_task_name(task["name"])
        if parsed is None:
            continue
        clip, kind = parsed
        jobs = cvat.all(f"/api/jobs?task_id={task['id']}")
        if not partial and any(j["state"] != "completed" for j in jobs):
            print(f"skip {task['name']}: not all jobs are completed")
            continue
        meta = cvat.call("GET", f"/api/tasks/{task['id']}/data/meta")
        shapes = cvat.call("GET", f"/api/tasks/{task['id']}/annotations")["shapes"]
        doc = (ball_labels(clip, meta, shapes, labels) if kind == "ball"
               else pose_labels(clip, meta, shapes, labels))
        path = out_dir / f"{clip}.{kind}.json"
        path.write_text(json.dumps(doc, indent=1) + "\n")
        count = len(doc["balls"] if kind == "ball" else doc["players"])
        print(f"wrote {path} ({count} {'balls' if kind == 'ball' else 'players'})")
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["setup", "export"])
    p.add_argument("--url", default="http://192.168.250.1:30180")
    p.add_argument("--user", default="tennis")
    p.add_argument("--password-file", type=Path, default=Path("~/.config/cvat/password").expanduser())
    p.add_argument("--samples", type=Path, default=Path("samples/samples.json"))
    p.add_argument("--image-quality", type=int, default=95)
    p.add_argument("--out-dir", type=Path, default=Path("labels"))
    p.add_argument("--partial", action="store_true", help="also export tasks not marked completed")
    a = p.parse_args(argv)
    cvat = Cvat(a.url, a.user, a.password_file.read_text().strip())
    if a.command == "setup":
        setup(cvat, json.loads(a.samples.read_text()), a.image_quality)
        return 0
    return 0 if export(cvat, a.out_dir, a.partial) else 1


if __name__ == "__main__":
    sys.exit(main())
