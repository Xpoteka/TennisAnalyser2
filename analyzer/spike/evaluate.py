"""Phase 0, step 6: accuracy, reliability curves and coverage at 95% precision.

    python evaluate.py --labels labels/ --out-dir out/ --results results/step6/

Reads the hand labels (`<clip>.ball.json`, `<clip>.pose.json`, see LABELING.md) and the model runs
in <out-dir>/ball, <out-dir>/pose and <out-dir>/pose/speed (or <out-dir>/pose-speed). Writes
results.json and one reliability plot per model and set.

Split. Labels are split in two halves: the calibration half fits the score -> confidence mapping
(isotonic regression), the test half reports every number below. Ball: alternating blocks of 50
frames per clip (neighbouring frames are almost the same picture, so single frames would leak).
Pose: alternating labelled frames per clip (60 frames = 1 s apart).

Ball, per frame in the labelled range (TrackNet's definitions):
  correct  prediction within R px of the label (R = 12 px at 3840x2160, TrackNet's 4 px at
           1280x720 scaled; also reported at 24 px)
  precision = TP / predictions, recall = TP / frames with a visible ball
  invented = frames without a visible ball that get a ball, raw and at confidence >= 0.95
  raw score = heatmap peak (WASB, TrackNetV2) or box score (YOLO), both in [0, 1]

Pose, per labelled player (matched to the prediction with the smallest mean keypoint distance):
  PCK@a    keypoint within a * size of the label, size = longer side of the label keypoints' box
           (a = 0.1 is close to a per-keypoint OKS of 0.5; a = 0.05 is also reported)
  near/far near = the larger of the two labelled players in a frame
  a missed player counts every one of its labelled keypoints as wrong
  jitter   on the 600 consecutive frames of the speed runs: RMS distance of each keypoint from
           the midpoint of its two neighbours, in % of box size, per 15-frame window; "standing"
           keeps windows whose hip centre moves < 3% of size

Coverage at 95% precision: on the test half, the share of labelled items (visible balls, near
wrist/elbow keypoints) whose calibrated confidence is >= 0.95, together with the precision those
shown items actually reach. The oracle column picks the threshold on the test half itself, so it
is an upper bound, not an honest number.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
ARMS = [KEYPOINTS.index(k) for k in ("left_elbow", "right_elbow", "left_wrist", "right_wrist")]
HIPS = [KEYPOINTS.index("left_hip"), KEYPOINTS.index("right_hip")]
BALL_RADII = (12.0, 24.0)
BALL_BLOCK = 50
PCK_ALPHAS = (0.1, 0.05)
SHOW = 0.95
TARGET_PRECISION = 0.95
GATES = {
    "ball_coverage": 0.60,  # of frames with a visible ball, shown as fact at 95% precision
    "ball_invented": 0.01,  # of frames without a visible ball, shown as fact
    "pose_near_arms_pck": 0.90,
    "pose_near_arms_coverage": 0.80,
}


# --- calibration -----------------------------------------------------------------------------

class Isotonic:
    """Monotone non-decreasing step function fitted by pool-adjacent-violators."""

    def __init__(self, scores: Iterable[float], correct: Iterable[bool]):
        pairs = sorted(zip(scores, correct))
        blocks: list[list[float]] = []  # [sum_correct, count, max_score]
        for s, c in pairs:
            blocks.append([float(c), 1.0, s])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
                a, b = blocks[-2], blocks.pop()
                a[0] += b[0]
                a[1] += b[1]
                a[2] = b[2]
        self.edges = [b[2] for b in blocks]
        self.values = [b[0] / b[1] for b in blocks]

    def __call__(self, score: float) -> float:
        if not self.values:
            return 0.0
        # A block covers the scores up to its largest calibration score; above the top block the
        # top value holds. Taking the block that contains the score keeps the mapping conservative
        # in the gaps (a score never gets the value of a block it is below).
        i = bisect_left(self.edges, score)
        return self.values[min(i, len(self.values) - 1)]


def reliability(scores: list[float], correct: list[bool], bins: int = 10) -> list[dict[str, Any]]:
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, s in enumerate(scores) if lo <= s < hi or (b == bins - 1 and s == 1.0)]
        if idx:
            out.append({"bin": [lo, hi], "n": len(idx), "mean_score": float(np.mean([scores[i] for i in idx])),
                        "share_correct": float(np.mean([correct[i] for i in idx]))})
    return out


def ece(curve: list[dict[str, Any]]) -> float | None:
    n = sum(b["n"] for b in curve)
    return sum(b["n"] * abs(b["mean_score"] - b["share_correct"]) for b in curve) / n if n else None


def coverage(conf: list[float], correct: list[bool], is_item: list[bool], threshold: float = SHOW) -> dict[str, Any]:
    """Share of items shown (conf >= threshold) and the precision of everything shown."""
    shown = [i for i, c in enumerate(conf) if c >= threshold]
    items = sum(is_item)
    return {
        "threshold": threshold,
        "coverage": sum(1 for i in shown if is_item[i]) / items if items else None,
        "precision": sum(1 for i in shown if correct[i]) / len(shown) if shown else None,
        "shown": len(shown),
        "items": items,
    }


def oracle_coverage(scores: list[float], correct: list[bool], is_item: list[bool]) -> float | None:
    """Best coverage of any raw-score threshold whose shown set reaches 95% precision (upper bound)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    items = sum(is_item)
    best, tp, n, k = 0.0, 0, 0, 0
    while k < len(order):
        s = scores[order[k]]
        while k < len(order) and scores[order[k]] == s:
            tp += correct[order[k]]
            n += 1
            k += 1
        if tp / n >= TARGET_PRECISION:
            best = max(best, sum(1 for i in order[:k] if is_item[i]) / items if items else 0.0)
    return best if items else None


# --- ball ------------------------------------------------------------------------------------

def ball_block_half(frame: int, first: int) -> str:
    return "calib" if ((frame - first) // BALL_BLOCK) % 2 == 0 else "test"


def ball_frames(label: dict[str, Any], run: dict[int, dict[str, Any]], radius: float) -> list[dict[str, Any]]:
    first, last = label["frames"]
    balls = {b["frame"]: (b["x"], b["y"]) for b in label["balls"]}
    rows = []
    for f in range(first, last + 1):
        pred = (run.get(f) or {}).get("ball")
        truth = balls.get(f)
        score = None
        if pred is not None:
            score = pred.get("peak", pred.get("score_raw"))
        dist = math.hypot(pred["x"] - truth[0], pred["y"] - truth[1]) if pred and truth else None
        rows.append({"frame": f, "half": ball_block_half(f, first), "visible": truth is not None,
                     "pred": pred is not None, "score": score,
                     "correct": dist is not None and dist <= radius, "dist": dist})
    return rows


def ball_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["correct"] for r in rows)
    preds = sum(r["pred"] for r in rows)
    visible = sum(r["visible"] for r in rows)
    empty = [r for r in rows if not r["visible"]]
    p = tp / preds if preds else None
    rc = tp / visible if visible else None
    return {
        "frames": len(rows), "visible": visible, "predictions": preds, "tp": tp,
        "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p and rc else None,
        "wrong_spot": sum(1 for r in rows if r["visible"] and r["pred"] and not r["correct"]),
        "invented_raw": sum(r["pred"] for r in empty) / len(empty) if empty else None,
        "empty_frames": len(empty),
    }


def evaluate_ball(rows: list[dict[str, Any]]) -> dict[str, Any]:
    calib = [r for r in rows if r["half"] == "calib" and r["pred"]]
    test = [r for r in rows if r["half"] == "test"]
    iso = Isotonic([r["score"] for r in calib], [r["correct"] for r in calib])
    conf = [iso(r["score"]) if r["pred"] else 0.0 for r in test]
    correct = [r["correct"] for r in test]
    visible = [r["visible"] for r in test]
    empty = [i for i, r in enumerate(test) if not r["visible"]]
    shown_test = [r for r in test if r["pred"]]
    return {
        "all": ball_counts(rows),
        "test": ball_counts(test),
        "reliability_raw_calib": reliability([r["score"] for r in calib], [r["correct"] for r in calib]),
        "reliability_calibrated_test": reliability([iso(r["score"]) for r in shown_test],
                                                   [r["correct"] for r in shown_test]),
        "coverage_at_095": coverage(conf, correct, visible),
        "invented_at_095": sum(1 for i in empty if conf[i] >= SHOW) / len(empty) if empty else None,
        "oracle_coverage": oracle_coverage([r["score"] if r["pred"] else -1.0 for r in test], correct, visible),
    }


# --- pose ------------------------------------------------------------------------------------

def label_size(kps: list[list[Any]]) -> float:
    pts = [(x, y) for x, y, s in kps if s != "outside"]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys)) if pts else 0.0


def match_players(labels: list[list[list[Any]]], preds: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Each labelled player gets the unused prediction with the smallest mean keypoint distance."""
    costs = []
    for li, lab in enumerate(labels):
        for pi, pred in enumerate(preds):
            d = [math.hypot(pred["keypoints"][k][0] - x, pred["keypoints"][k][1] - y)
                 for k, (x, y, s) in enumerate(lab) if s != "outside"]
            if d:
                costs.append((float(np.mean(d)), li, pi))
    out: list[dict[str, Any] | None] = [None] * len(labels)
    used = set()
    for cost, li, pi in sorted(costs):
        if out[li] is None and pi not in used and cost <= label_size(labels[li]):
            out[li] = preds[pi]
            used.add(pi)
    return out


def pose_rows(label: dict[str, Any], run: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    by_frame: dict[int, list[list[list[Any]]]] = defaultdict(list)
    for p in label["players"]:
        by_frame[p["frame"]].append(p["keypoints"])
    rows = []
    for n, f in enumerate(sorted(label["frames"])):
        players = by_frame.get(f, [])
        if not players:
            continue
        sizes = [label_size(p) for p in players]
        near = int(np.argmax(sizes))
        matched = match_players(players, (run.get(f) or {}).get("players", []))
        for i, (lab, pred) in enumerate(zip(players, matched)):
            for k, (x, y, state) in enumerate(lab):
                if state == "outside":
                    continue
                if pred is None:
                    dist, score = None, None
                else:
                    px, py, score = pred["keypoints"][k]
                    dist = math.hypot(px - x, py - y)
                rows.append({"frame": f, "half": "calib" if n % 2 == 0 else "test", "kp": k,
                             "who": "near" if i == near else "far",
                             "size": sizes[i], "dist": dist, "score": score})
    return rows


def pck(rows: list[dict[str, Any]], alpha: float) -> float | None:
    return sum(1 for r in rows if r["dist"] is not None and r["dist"] <= alpha * r["size"]) / len(rows) if rows else None


def evaluate_pose(rows: list[dict[str, Any]]) -> dict[str, Any]:
    alpha = PCK_ALPHAS[0]
    out: dict[str, Any] = {}
    test = [r for r in rows if r["half"] == "test"]
    for who in ("near", "far"):
        sel = [r for r in rows if r["who"] == who]
        out[who] = {
            "keypoints": len(sel),
            "missed_players": len({(r["frame"], r["size"]) for r in sel if r["dist"] is None}),
            **{f"pck@{a}": pck(sel, a) for a in PCK_ALPHAS},
            "arms": {f"pck@{a}": pck([r for r in sel if r["kp"] in ARMS], a) for a in PCK_ALPHAS},
            "per_keypoint": {KEYPOINTS[k]: pck([r for r in sel if r["kp"] == k], alpha) for k in range(17)},
            "test_arms_pck": pck([r for r in test if r["who"] == who and r["kp"] in ARMS], alpha),
        }
    calib = [r for r in rows if r["half"] == "calib" and r["score"] is not None]
    ok = lambda r: r["dist"] is not None and r["dist"] <= alpha * r["size"]
    iso = Isotonic([r["score"] for r in calib], [ok(r) for r in calib])
    arms_test = [r for r in test if r["who"] == "near" and r["kp"] in ARMS]
    conf = [iso(r["score"]) if r["score"] is not None else 0.0 for r in arms_test]
    scored_test = [r for r in test if r["score"] is not None]
    out["reliability_raw_calib"] = reliability([min(max(r["score"], 0.0), 1.0) for r in calib], [ok(r) for r in calib])
    out["reliability_calibrated_test"] = reliability([iso(r["score"]) for r in scored_test], [ok(r) for r in scored_test])
    out["near_arms_coverage_at_095"] = coverage(conf, [ok(r) for r in arms_test], [True] * len(arms_test))
    out["near_arms_oracle_coverage"] = oracle_coverage(
        [r["score"] if r["score"] is not None else -1.0 for r in arms_test], [ok(r) for r in arms_test], [True] * len(arms_test))
    return out


def box_size(box: list[float]) -> float:
    return max(box[2] - box[0], box[3] - box[1])


def jitter(frames: dict[int, dict[str, Any]], window: int = 15, still: float = 0.03) -> dict[str, Any]:
    """Keypoint wobble from consecutive frames of one run.

    Players are linked frame to frame by box centre; in each frame the largest box is the near
    player. Each window of `window` consecutive frames gives the RMS distance of every keypoint
    from the midpoint of its two neighbours, in % of box size. Real motion over 2/60 s is close
    to linear, so this is mostly noise. `standing` keeps windows whose hip centre moves less than
    `still` x size; `all` keeps every window.
    """
    tracks: list[dict[int, tuple[str, dict[str, Any]]]] = []
    for f in sorted(frames):
        players = frames[f].get("players", [])
        sizes = [box_size(p["box"]) for p in players]
        for i, p in enumerate(players):
            who = "near" if sizes[i] == max(sizes) else "far"
            cx, cy = (p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2
            track = next((t for t in tracks if f - 1 in t and t[f - 1][0] == who and math.hypot(
                (t[f - 1][1]["box"][0] + t[f - 1][1]["box"][2]) / 2 - cx,
                (t[f - 1][1]["box"][1] + t[f - 1][1]["box"][3]) / 2 - cy) < 0.3 * sizes[i]), None)
            if track is None:
                track = {}
                tracks.append(track)
            track[f] = (who, p)
    values: dict[str, dict[str, list[float]]] = {w: {"standing": [], "all": []} for w in ("near", "far")}
    for t in tracks:
        fs = sorted(t)
        for s in range(0, len(fs) - window + 1, window):
            seg = fs[s:s + window]
            if seg[-1] - seg[0] != window - 1:
                continue
            who = t[seg[0]][0]
            ps = [t[f][1] for f in seg]
            size = float(np.median([box_size(p["box"]) for p in ps]))
            kp = np.array([[p["keypoints"][k][:2] for k in range(17)] for p in ps])  # frames x 17 x 2
            dev = np.linalg.norm(kp[1:-1] - (kp[:-2] + kp[2:]) / 2, axis=2)
            value = float(np.sqrt((dev ** 2).mean()) / size * 100)
            values[who]["all"].append(value)
            if np.ptp(kp[:, HIPS].mean(axis=1), axis=0).max() <= still * size:
                values[who]["standing"].append(value)
    return {w: {k: {"windows": len(v), "rms_pct_of_size": float(np.median(v)) if v else None}
                for k, v in by.items()} for w, by in values.items()}


# --- io and report ---------------------------------------------------------------------------

RUN_RE = re.compile(r"^(?P<clip>.+?)(?:\.f(?P<start>\d+))?\.(?P<model>[a-z0-9-]+)\.(?P<runtime>xpu|openvino|cpu)\.(?P<w>\d+)(?:\.(?P<prec>fp\d+))?\.jsonl$")
POSE_RE = re.compile(r"^(?P<clip>.+?)\.(?P<model>yolo11-pose|rtmpose)-(?P<size>[a-z])\.(?P<runtime>xpu|openvino|cpu)\.(?P<w>\d+)\.jsonl$")


def read_jsonl(path: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    with path.open() as f:
        meta = json.loads(f.readline())["meta"]
        return meta, {(r := json.loads(line))["frame"]: r for line in f if line.strip()}


def plot_reliability(curves: dict[str, list[dict[str, Any]]], title: str, path: Path) -> None:
    s, m = 480, 50
    img = np.full((s + 2 * m, s + 2 * m, 3), 255, np.uint8)
    cv2.rectangle(img, (m, m), (m + s, m + s), (0, 0, 0), 1)
    cv2.line(img, (m, m + s), (m + s, m), (180, 180, 180), 1)
    for k in range(11):
        v = m + int(s * k / 10)
        cv2.putText(img, f"{k / 10:.1f}", (v - 12, m + s + 18), 0, 0.35, (0, 0, 0), 1)
        cv2.putText(img, f"{1 - k / 10:.1f}", (8, v + 4), 0, 0.35, (0, 0, 0), 1)
    colours = [(200, 80, 0), (0, 140, 255), (0, 160, 0), (180, 0, 180)]
    for c, (name, curve) in enumerate(curves.items()):
        col = colours[c % len(colours)]
        pts = [(m + int(s * b["mean_score"]), m + s - int(s * b["share_correct"])) for b in curve]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, col, 2)
        for p, b in zip(pts, curve):
            cv2.circle(img, p, 3 + min(6, int(math.log10(b["n"] + 1) * 2)), col, -1)
        cv2.putText(img, name, (m + 10, m + 20 + 18 * c), 0, 0.45, col, 1)
    cv2.putText(img, title, (m, 30), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "score (x) vs share correct (y); dot size ~ log n", (m, m + s + 38), 0, 0.4, (90, 90, 90), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args(argv)
    results: dict[str, Any] = {"ball": {}, "pose": {}, "jitter": {},
                               "settings": {"ball_radii_px": BALL_RADII, "ball_block": BALL_BLOCK,
                                            "pck_alphas": PCK_ALPHAS, "show_threshold": SHOW, "gates": GATES}}

    # Ball: pool all clips per configuration.
    ball_rows: dict[str, dict[float, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    per_clip: dict[str, dict[str, Any]] = defaultdict(dict)
    for path in sorted((a.out_dir / "ball").glob("*.jsonl")):
        m = RUN_RE.match(path.name)
        label_path = a.labels / f"{m['clip']}.ball.json" if m else None
        if not m or not label_path.exists():
            continue
        cfg = f"{m['model']}.{m['runtime']}.{m['w']}.{m['prec']}"
        _, run = read_jsonl(path)
        label = json.loads(label_path.read_text())
        for r in BALL_RADII:
            rows = ball_frames(label, run, r)
            ball_rows[cfg][r] += [{**row, "clip": m["clip"]} for row in rows]
        per_clip[cfg][m["clip"]] = ball_counts(ball_frames(label, run, BALL_RADII[0]))
    for cfg, by_r in sorted(ball_rows.items()):
        res = {f"r{int(r)}": evaluate_ball(rows) for r, rows in by_r.items()}
        res["per_clip_r12"] = per_clip[cfg]
        res["clips"] = sorted(per_clip[cfg])
        results["ball"][cfg] = res
        plot_reliability({"raw (calibration half)": res["r12"]["reliability_raw_calib"],
                          "calibrated (test half)": res["r12"]["reliability_calibrated_test"]},
                         f"ball {cfg}, correct = within 12 px", a.results / f"reliability_ball_{cfg}.png")

    # Pose: pool all clips per configuration.
    pose_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((a.out_dir / "pose").glob("*.jsonl")):
        m = POSE_RE.match(path.name)
        label_path = a.labels / f"{m['clip']}.pose.json" if m else None
        if not m or not label_path.exists():
            continue
        cfg = f"{m['model']}-{m['size']}.{m['runtime']}"
        _, run = read_jsonl(path)
        pose_all[cfg] += [{**r, "clip": m["clip"]} for r in pose_rows(json.loads(label_path.read_text()), run)]
    for cfg, rows in sorted(pose_all.items()):
        res = evaluate_pose(rows)
        res["per_clip_near_arms_pck@0.1"] = {
            c: pck([r for r in rows if r["clip"] == c and r["who"] == "near" and r["kp"] in ARMS], 0.1)
            for c in sorted({r["clip"] for r in rows})}
        results["pose"][cfg] = res
        plot_reliability({"raw (calibration half)": res["reliability_raw_calib"],
                          "calibrated (test half)": res["reliability_calibrated_test"]},
                         f"pose {cfg}, correct = PCK@0.1", a.results / f"reliability_pose_{cfg}.png")

    speed_dir = next((d for d in (a.out_dir / "pose" / "speed", a.out_dir / "pose-speed") if d.is_dir()), None)
    for path in sorted(speed_dir.glob("*.jsonl")) if speed_dir else []:
        m = POSE_RE.match(path.name)
        if m:
            results["jitter"][f"{m['model']}-{m['size']}.{m['runtime']}"] = jitter(read_jsonl(path)[1])

    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {a.results / 'results.json'}: {len(results['ball'])} ball and {len(results['pose'])} pose configurations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
