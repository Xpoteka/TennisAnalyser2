"""Step 8: one static view per setup, one lens/mode per fit."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from court import LINES, POINTS
from keypoints import load_points, refine


def lens(f, cx, cy, k1, k2):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]]), np.array([k1, k2, 0., 0., 0.])


def initialize(views, size, fixed):
    width, height = size
    k, dist = fixed if fixed is not None else lens(width / 2, width / 2, height / 2, 0, 0)
    poses = []
    complete = []
    for i, (xyz, uv) in enumerate(views):
        if len(xyz) < 6 or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
            raise ValueError("Need at least six non-collinear observations per setup")
        ok, r, t = cv2.solvePnP(xyz, uv, k, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("Pose initialization failed")
        poses.append((r, t))
        if np.count_nonzero(xyz[:, 2]) >= 2:
            complete.append(i)

    # With just one point off the plane, OpenCV's internal DLT can give an inverted
    # pose even when given solvePnP guesses. Initialize intrinsics on two-post views.
    if fixed is None:
        if not complete:
            raise ValueError("Self-calibration needs a view of both posts")
        _, k, dist, rs, ts = cv2.calibrateCamera(
            [views[i][0].astype(np.float32) for i in complete],
            [views[i][1].astype(np.float32) for i in complete], size, k, dist,
            [poses[i][0] for i in complete], [poses[i][1] for i in complete],
            flags=(cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_USE_EXTRINSIC_GUESS
                   | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3),
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-10))
        for i, r, t in zip(complete, rs, ts):
            poses[i] = (r, t)

    return k, dist, poses


def calibrate(views, size, fixed=None):
    """List of (xyz, uv) arrays. Pass fixed=(K, dist) from ChArUco to fit only poses."""
    width, height = size
    k, dist, poses = initialize(views, size, fixed)
    # Include every observation in the joint fit and its covariance. Parameterize
    # the pose by the optical centre C so the height variance is on the diagonal.
    initial = []
    for r, t in poses:
        initial.extend(np.r_[r.ravel(), (-cv2.Rodrigues(r)[0].T @ t).ravel()])
    if fixed is None:
        initial.extend([k[0, 0], k[0, 2], k[1, 2], *dist.ravel()[:2]])

    def residuals(params):
        camera = fixed if fixed is not None else lens(*params[-5:])
        errors = []
        for i, (xyz, uv) in enumerate(views):
            r, centre = params[6 * i : 6 * (i + 1)].reshape(2, 3)
            t = -cv2.Rodrigues(r)[0] @ centre
            projected = cv2.projectPoints(xyz, r, t, *camera)[0]
            errors.append(projected.reshape(-1, 2) - uv)
        return np.vstack(errors).ravel()

    fit = least_squares(residuals, initial, x_scale="jac", ftol=1e-12)
    dof = len(fit.fun) - len(initial)
    if not fit.success or dof <= 0 or np.linalg.matrix_rank(fit.jac) < len(initial):
        raise ValueError("Calibration unconstrained or did not converge")
    # Linearized one-sigma errors with iid image-coordinate noise estimated from residuals.
    sigma = np.sqrt(2 * fit.cost / dof)
    std = np.linalg.norm(np.linalg.pinv(fit.jac), axis=1) * sigma
    if fixed is None:
        k, dist = lens(*fit.x[-5:])
    if k[0, 0] <= 0 or not (0 <= k[0, 2] < width and 0 <= k[1, 2] < height):
        raise ValueError("Invalid intrinsics")
    results = []
    start = 0
    for i, (xyz, _) in enumerate(views):
        r, centre = fit.x[6 * i : 6 * (i + 1)].reshape(2, 3)
        sr, sc = std[6 * i : 6 * (i + 1)].reshape(2, 3)
        rotation = cv2.Rodrigues(r)[0]
        if centre[2] <= 0 or np.any((xyz - centre) @ rotation[2] <= 0):
            raise ValueError("Camera below floor or observations behind camera")
        error = np.linalg.norm(fit.fun.reshape(-1, 2)[start:start + len(xyz)], axis=1)
        start += len(xyz)
        median = float(np.median(error))
        results.append({
            "rvec_rad": r.tolist(), "rvec_std_rad": sr.tolist(),
            "position_m": centre.tolist(), "position_std_m": sc.tolist(),
            "height_m": centre[2], "height_std_m": sc[2],
            "error_px": error.tolist(), "median_px": median, "max_px": float(error.max()),
            "passes_4k": median <= 3 if size == (3840, 2160) else None,
        })
    return {
        "size": list(size), "shared_intrinsics": True,
        "K": k.tolist(), "distortion": dist.ravel().tolist(),
        "intrinsics_std": None if fixed is not None else dict(zip(
            ("f_px", "cx_px", "cy_px", "k1", "k2"), std[-5:].tolist())),
        "noise_std_px": sigma, "degrees_of_freedom": dof,
        "confidence": None, "uncertainty": "local 1 sigma, iid pixel residuals; no independent truth",
        "setups": results,
    }


def frame(path, seek_ms):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if seek_ms and not video.set(cv2.CAP_PROP_POS_MSEC, seek_ms):
            raise ValueError(f"Cannot seek {path}")
        ok, image = video.read()
        if not ok:
            raise ValueError(f"Cannot decode {path}")
        # FFmpeg backend reports the decoded presentation timestamp relative to stream start.
        return image, video.get(cv2.CAP_PROP_POS_MSEC)
    finally:
        video.release()


def overlay(image, camera, setup, points):
    r = np.array(setup["rvec_rad"])
    t = -cv2.Rodrigues(r)[0] @ setup["position_m"]
    for a, b in LINES:
        # A straight court line need not project to a straight segment.
        xyz = np.linspace(a, b, 151)
        uv = cv2.projectPoints(xyz, r, t, *camera)[0]
        cv2.polylines(image, [np.rint(uv).astype(np.int32)], False, (0, 240, 255), 3, cv2.LINE_AA)
    for point in points.values():
        xy = tuple(np.rint(point["xy"]).astype(int))
        cv2.circle(image, xy, 13, (240, 55, 210), 3, cv2.LINE_AA)
    if image.shape[1] > 1920:
        scale = 1920 / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def leave_one_out(views, size, fixed=None):
    """Held-out error per setup: refit without one point, project that point, repeat for all.

    The in-sample error flatters a fit with few points; this is what the gate is applied to.
    """
    out = []
    for i, (xyz, uv) in enumerate(views):
        errors = []
        for j in range(len(xyz)):
            keep = np.arange(len(xyz)) != j
            subset = list(views)
            subset[i] = (xyz[keep], uv[keep])
            try:
                report = calibrate(subset, size, fixed)
            except ValueError:
                errors.append(None)  # cannot fit without this point: no held-out value, not a guess
                continue
            setup = report["setups"][i]
            r = np.array(setup["rvec_rad"])
            t = -cv2.Rodrigues(r)[0] @ np.array(setup["position_m"])
            projected = cv2.projectPoints(xyz[j:j + 1], r, t, np.array(report["K"]),
                                          np.array(report["distortion"]))[0].ravel()
            errors.append(float(np.linalg.norm(projected - uv[j])))
        values = [e for e in errors if e is not None]
        median = float(np.median(values)) if values else None
        out.append({"loo_error_px": errors, "loo_median_px": median,
                    "loo_max_px": max(values) if values else None,
                    "passes_4k": None if median is None or size != (3840, 2160) else median <= 3})
    return out


def run(samples, out, strips=None, points_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((samples / "samples.json").read_text())
    seeds = json.loads(strips.read_text()) if strips else None
    data = {}
    views = []
    for clip in manifest["clips"]:
        name = clip["setup"]
        if seeds is not None:
            seed = seeds[name]
            image, pts = frame(samples / clip["file"], seed["seek_ms"])
            record = {"setup": name, "video": clip["file"], "seek_ms": seed["seek_ms"],
                      "pts_from_start_ms": pts, "size": list(image.shape[1::-1]),
                      "points": {n: refine(image[:, :, 2], s) for n, s in seed["points"].items()}}
            del image
            path = out / f"{name}.json"
            path.write_text(json.dumps(record, indent=2) + "\n")
        else:
            path = points_dir / f"{name}.json"
        record = load_points(path)
        if record["setup"] != name or record["video"] != clip["file"] or name in data:
            raise ValueError("Setup or clip mismatch")
        data[name] = record
        points = record["points"]
        views.append((np.array([POINTS[n] for n in points], float),
                      np.array([p["xy"] for p in points.values()], float)))

    sizes = {tuple(d["size"]) for d in data.values()}
    if len(sizes) != 1:
        raise ValueError("Expected one image size")
    size = sizes.pop()
    report = calibrate(views, size)
    # Gate on held-out error; the in-sample pass flag is kept under its own name.
    for setup, held_out in zip(report["setups"], leave_one_out(views, size)):
        setup["passes_4k_in_sample"] = setup.pop("passes_4k")
        setup.update(held_out)
    camera = np.array(report["K"]), np.array(report["distortion"])
    report["setups"] = dict(zip(data, report["setups"]))
    for name, record in data.items():
        setup = report["setups"][name]
        setup["error_px"] = dict(zip(record["points"], setup["error_px"]))
        setup["loo_error_px"] = dict(zip(record["points"], setup["loo_error_px"]))
        image, pts = frame(samples / record["video"], record["seek_ms"])
        if list(image.shape[1::-1]) != record["size"] or abs(pts - record["pts_from_start_ms"]) > 0.01:
            raise ValueError(f"Frame mismatch for {name}")
        if not cv2.imwrite(str(out / f"{name}.png"), overlay(image, camera, setup, record["points"])):
            raise OSError(f"Cannot write overlay for {name}")
        del image
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--strips", type=Path)
    source.add_argument("--points-dir", type=Path)
    run(**vars(parser.parse_args()))
