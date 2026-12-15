"""Phase 0, step 5: parity check – do the runtimes give the same answers for the same model?

    python parity.py --out-dir /work/out

Groups the runs in <out-dir>/pose and <out-dir>/ball by everything except the runtime, and compares
each runtime with a reference (XPU if it ran, else OpenVINO on the GPU), frame by frame:

  pose  players matched by box IoU >= 0.5; distance in px between keypoints both runs scored
        >= 0.3; share of players that found a partner
  ball  share of frames where both runs agree on "ball / no ball"; distance in px where both found one

Writes <out-dir>/parity.json. Proposed gate for fp32 pairs (fp16 is reported, not gated):
pose median <= 1 px, p95 <= 4 px, >= 99% players matched; ball >= 99% agreement, p95 <= 2 px.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

POSE_KP_MIN_SCORE = 0.3
POSE_IOU_MIN = 0.5
GATE = {
    "pose": {"median_px": 1.0, "p95_px": 4.0, "matched": 0.99},
    "ball": {"agreement": 0.99, "p95_px": 2.0},
}
VOLATILE_META = {"run", "runtime", "device", "versions", "precision"}
RUNTIME_ORDER = ("xpu", "openvino", "cpu")


def read_run(path: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    with path.open() as f:
        meta = json.loads(f.readline())["meta"]
        frames = {(r := json.loads(line))["frame"]: r for line in f if line.strip()}
    return meta, frames


def group_key(meta: dict[str, Any]) -> str:
    """Everything that must be equal for two runs to be comparable (fp16 vs fp32 is its own pair)."""
    return json.dumps({k: v for k, v in meta.items() if k not in VOLATILE_META}, sort_keys=True)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def iou(a: list[float | None], b: list[float | None]) -> float:
    if None in a or None in b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_players(ref: list[dict], other: list[dict]) -> list[tuple[dict, dict]]:
    """Greedy one-to-one matching by box IoU, best pairs first."""
    pairs = sorted(((iou(r["box"], o["box"]), i, j) for i, r in enumerate(ref) for j, o in enumerate(other)),
                   reverse=True)
    used_r, used_o, out = set(), set(), []
    for score, i, j in pairs:
        if score < POSE_IOU_MIN or i in used_r or j in used_o:
            continue
        used_r.add(i), used_o.add(j)
        out.append((ref[i], other[j]))
    return out


def compare_pose(ref: dict[int, dict], other: dict[int, dict]) -> dict[str, Any]:
    dists: list[float] = []
    players = matched = 0
    common = sorted(ref.keys() & other.keys())
    for frame in common:
        a, b = ref[frame]["players"], other[frame]["players"]
        pairs = match_players(a, b)
        players += max(len(a), len(b))
        matched += len(pairs)
        for pa, pb in pairs:
            for (xa, ya, sa), (xb, yb, sb) in zip(pa["keypoints"], pb["keypoints"]):
                if None in (xa, ya, sa, xb, yb, sb):
                    continue  # non-finite model output: nothing to compare
                if sa >= POSE_KP_MIN_SCORE and sb >= POSE_KP_MIN_SCORE:
                    dists.append(((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5)
    return {"frames": len(common), "players": players,
            "matched": round(matched / players, 4) if players else None,
            "keypoints": len(dists), "median_px": percentile(dists, 0.5), "p95_px": percentile(dists, 0.95),
            "max_px": round(max(dists), 3) if dists else None}


def compare_ball(ref: dict[int, dict], other: dict[int, dict]) -> dict[str, Any]:
    dists: list[float] = []
    agree = 0
    common = sorted(ref.keys() & other.keys())
    for frame in common:
        a, b = ref[frame]["ball"], other[frame]["ball"]
        if (a is None) == (b is None):
            agree += 1
        if a is not None and b is not None and None not in (a["x"], a["y"], b["x"], b["y"]):
            dists.append(((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5)
    return {"frames": len(common), "agreement": round(agree / len(common), 4) if common else None,
            "both_found": len(dists), "median_px": percentile(dists, 0.5), "p95_px": percentile(dists, 0.95),
            "max_px": round(max(dists), 3) if dists else None}


def passes(kind: str, m: dict[str, Any]) -> bool | None:
    g = GATE[kind]
    if m["frames"] == 0:
        return None
    if kind == "pose":
        if m["median_px"] is None:
            return m["matched"] is None or m["matched"] >= g["matched"]
        return m["median_px"] <= g["median_px"] and m["p95_px"] <= g["p95_px"] and \
            (m["matched"] is None or m["matched"] >= g["matched"])
    return m["agreement"] >= g["agreement"] and (m["p95_px"] is None or m["p95_px"] <= g["p95_px"])


def compare_dir(kind: str, files: Iterable[Path]) -> list[dict[str, Any]]:
    groups: dict[str, list[tuple[dict, dict]]] = {}
    for path in files:
        meta, frames = read_run(path)
        key = group_key(meta) + (f"|{meta['precision']}" if "precision" in meta else "")
        groups.setdefault(key, []).append((meta, frames))
    results = []
    for runs in groups.values():
        runs.sort(key=lambda r: RUNTIME_ORDER.index(r[0]["runtime"]))
        ref_meta, ref_frames = runs[0]
        for meta, frames in runs[1:]:
            m = compare_pose(ref_frames, frames) if kind == "pose" else compare_ball(ref_frames, frames)
            gated = meta.get("precision", "fp32") == "fp32"
            results.append({"kind": kind, "reference": ref_meta["run"], "other": meta["run"], **m,
                            "gated": gated, "pass": passes(kind, m) if gated else None})
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=Path("out"))
    a = p.parse_args(argv)

    results = compare_dir("pose", sorted((a.out_dir / "pose").glob("*.jsonl"))) + \
        compare_dir("ball", sorted((a.out_dir / "ball").glob("*.jsonl")))
    (a.out_dir / "parity.json").write_text(json.dumps({"gate": GATE, "pairs": results}, indent=2))
    for r in results:
        verdict = {True: "PASS", False: "FAIL", None: "info"}[r["pass"]]
        print(f"{verdict:4}  {r['other']}  vs  {r['reference']}: median {r['median_px']} px, p95 {r['p95_px']} px")
    if not results:
        print("no comparable runs found", file=sys.stderr)
        return 2
    return 0 if all(r["pass"] is not False for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
