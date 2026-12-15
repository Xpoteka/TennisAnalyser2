# Phase 0 GPU spike

Throwaway spike code that answers one question: does the Intel Arc Pro B70 run pose and ball
tracking well enough, and on which runtime (PyTorch XPU or OpenVINO)? The plan with candidates,
metrics and pass marks lives in the project's spike plan doc. Results go into
`docs/decisions.md` when the spike is done.

## Step 1: environment check

`env_check.py` checks, from inside the container, that:

1. `/dev/dri/renderD*` is mapped and accessible,
2. PyTorch sees the `xpu` device and a ResNet-50 runs at least 3x faster than on the CPU,
3. OpenVINO sees a `GPU` device and the same model runs at least 3x faster than on the CPU,
4. OpenVINO GPU output matches PyTorch CPU output (relative error at most 5%, because OpenVINO GPU defaults to FP16).

OpenVINO lists an integrated GPU as another `GPU.n` device, so the check uses the first **discrete**
GPU and never falls back to an iGPU. Every GPU it sees is listed under `openvino.gpus`. To force a
device, pass `-e OV_DEVICE=GPU.1`.

It prints a JSON report plus `GO` or `NO-GO` with reasons, writes the report to
`/work/out/env_check.json`, and exits 1 on NO-GO. The model has random weights; this measures
the hardware path, not accuracy.

### Run on TrueNAS

CI publishes the image to `ghcr.io/xpoteka/tennis-analyzer-spike` (see "Image releases" below),
so TrueNAS only pulls it. On the TrueNAS shell, from this folder of the repo:

```bash
getent group render                     # note the gid
RENDER_GID=<gid> SPIKE_DATA=/mnt/<pool>/tennis sudo -E docker compose up
cat /mnt/<pool>/tennis/spike-out/env_check.json
```

`SPIKE_DATA` must contain a `samples/` folder (mounted read-only, used from step 3 on) and gets a
`spike-out/` folder for results. Add `--build` to build the image on TrueNAS instead of pulling it.
A TrueNAS custom app with the same `image`, `devices`, `group_add` and `volumes` settings as
`compose.yaml` works too.

If the repository is private, its packages are private too: log in once with
`sudo docker login ghcr.io -u <github user>` and a personal access token with `read:packages`.

## Image releases

`.github/workflows/analyzer-spike-image.yml` runs the tests and builds the image:

| Trigger | Published tags |
| --- | --- |
| Pull request | none (build check only) |
| Push to `main` touching `analyzer/spike/` | `main`, `sha-<short commit>` |
| Git tag `v1.2.3` | `1.2.3`, `1.2`, `latest` |

Pick a tag on TrueNAS with `SPIKE_TAG=<tag>`; the default is `main`.

### Known-good TrueNAS setup

As a custom app: enable **Use all GPUs** (TrueNAS refuses `/dev/dri` as a manual device). The app
runs as `apps` (568:568), so `spike-out/` and `models/` must be writable by that user.

## Step 3: pose runs

`pose_run.py` runs one pose model on one clip and writes per-frame JSON:

```bash
python pose_run.py --video /work/samples/rally.mp4 --model yolo11-pose --size x --runtime openvino \
    --out-dir /work/out/pose --models-dir /work/models --max-frames 600
```

| Option | Values |
| --- | --- |
| `--model` | `yolo11-pose` (one-stage), `rtmpose` (YOLO11x finds people, RTMPose body7 puts keypoints on each) |
| `--size` | `m`, `l`, `x` for YOLO11-Pose; `m`, `x` for RTMPose |
| `--runtime` | `xpu` or `openvino`; RTMPose is ONNX-only, so OpenVINO only |
| `--imgsz` | detector input size, default 1280 (4K frames are scaled down to this) |
| `--stride`, `--max-frames` | sample fewer frames for quick runs |

`pose_matrix.py` runs all six candidates on every video in `samples/` and writes `matrix.json`
with the FPS of each, or the error if one fails. In the TrueNAS app, set the command to:

```
python pose_matrix.py --samples /work/samples --out-dir /work/out/pose --models-dir /work/models --max-frames 600
```

Output per run, in `out/pose/`:

- `<clip>.<model>-<size>.<runtime>.<imgsz>.jsonl`: line 1 is the run metadata, then one line per
  frame: `{"frame", "t_ms", "players": [{"box", "box_score_raw", "keypoints": [[x, y, score_raw] x17]}]}`.
  A frame without people has `"players": []`. Scores are raw model outputs, not calibrated (step 6).
- `<run>.timing.json`: first-frame time (compilation), then mean decode and inference ms per frame and FPS.

The first run downloads the weights (Ultralytics, OpenMMLab) into `models/` and exports the
OpenVINO versions there, so later runs start quickly.

## Step 4: ball runs

`ball_run.py` runs one ball tracker on consecutive frames of one clip:

```bash
python ball_run.py --video /work/samples/rally.mp4 --model wasb --runtime openvino \
    --start-frame 1200 --max-frames 500 --out-dir /work/out/ball --models-dir /work/models
```

| Option | Values |
| --- | --- |
| `--model` | `wasb` (HRNet, BMVC 2023), `tracknetv2` (WASB authors' re-trained TrackNetV2), `yolo-ball` (YOLO11x "sports ball", baseline) |
| `--runtime` | `xpu` or `openvino` |
| `--inp-width` | heatmap model input: `512` (the models' training size), `1024`, `1536`; height follows 16:9 |
| `--precision` | `fp32` (default) or `fp16` |
| `--start-frame`, `--max-frames` | the stretch to process, e.g. one labeled run |

`ball_matrix.py` runs seven combinations on every clip and writes `out/ball/matrix.json`.

**Weights (one-time manual download).** The WASB tennis weights are on Google Drive, which
doesn't allow reliable scripted downloads. Download both files and put them in `<models>/wasb/`
(on TrueNAS `/mnt/HDDs/tennis/models/wasb/`):

| File | Link |
| --- | --- |
| `wasb_tennis_best.pth.tar` | https://drive.google.com/file/d/14AeyIOCQ2UaQmbZLNQJa1H_eSwxUXk7z |
| `tracknetv2_tennis_best.pth.tar` | https://drive.google.com/file/d/1BCnmvDX-LZpbkk4vlMEXMm-uzCoqJzDx |

The model code is vendored, unchanged, in `third_party/wasb/` (MIT licence, see the file there).

Output per run, in `out/ball/`:

- `<clip>.f<start>.<model>.<runtime>.<width>.<precision>.jsonl`: line 1 is the metadata, then one
  line per frame: `{"frame", "t_ms", "ball": {"x", "y", "score_raw", "peak"} or null, "candidates": [[x, y, score_raw], ...]}`.
  `score_raw` is the summed heatmap inside the chosen blob (WASB's own score), not a probability.
  `ball` is null when no candidate passes the heatmap threshold; nothing is interpolated.
- `<run>.timing.json`: first-window time (compilation), mean inference ms per frame and FPS.

## Step 5: benchmark sweep, parity check, CPU baseline

`sweep.py` runs every pose and ball candidate over the clips listed in `samples/samples.json`
(written with the clips; see `LABELING.md`):

| Group | What | Why |
| --- | --- | --- |
| `pose-labels` | each clip, every 60th frame from 0 | exactly the pose label frames, input for step 6 |
| `pose-speed` | 600 consecutive frames of the first clip | throughput |
| `ball` | each ball clip's labeled 500-frame range | input for step 6, throughput |

Every group includes the CPU baseline (`--runtime cpu`, OpenVINO on the CPU). In the TrueNAS app:

```
python sweep.py --samples /work/samples --out-dir /work/out --models-dir /work/models
python parity.py --out-dir /work/out
```

`sweep.json` lists each run's FPS or error. `parity.py` compares the runtimes of the same model
frame by frame (keypoint and ball distance in px, ball/no-ball agreement) and writes `parity.json`.
Proposed gate for fp32 pairs: pose median ≤ 1 px and p95 ≤ 4 px with ≥ 99% of players matched;
ball ≥ 99% agreement and p95 ≤ 2 px. fp16 pairs are reported, not gated.

## Step 6: accuracy, reliability curves, coverage at 95% precision

`evaluate.py` scores the step 5 outputs against the hand labels (`LABELING.md`) and fits the
score → confidence mapping (isotonic regression, half the frames to fit, the other half to test).
The metric definitions are in the module docstring; the findings are in [RESULTS.md](RESULTS.md).

```bash
python evaluate.py --labels /mnt/HDDs/tennis/labels --out-dir /mnt/HDDs/tennis/spike-out \
  --results results/step6
```

It needs only the dev requirements and runs on the CPU in a few seconds. `results/step6/` holds
`results.json` and one reliability plot per model.

## Step 8 – camera calibration from the court

**Held out, only setup A passes the median ≤ 3 px gate at 3840×2160; B, C and D miss it by
0.7–1 px.** In-sample all four are below 3 px, but with 8–9 points per view that flatters the fit,
so the gate is applied to the leave-one-out error: refit without one point, project it, repeat
for every point. These are four separate clips of one DJI Osmo Pocket 3 at one low height. The
same lens and recording mode share a focal length of **2249.6 ± 7.5 px** across all four fits.

| Setup / overlay | Points | In-sample median (max) px | Held-out median (max) px | Camera height (m) | Gate (held out) |
| --- | ---: | ---: | ---: | ---: | --- |
| [A](results/step8/A.png) | 8 | 0.66 (3.34) | 1.88 (4.21) | 1.275 ± 0.011 | Pass |
| [B](results/step8/B.png) | 9 | 1.92 (5.96) | 3.98 (8.72) | 1.277 ± 0.010 | Fail |
| [C](results/step8/C.png) | 9 | 2.80 (3.24) | 3.72 (8.14) | 1.266 ± 0.009 | Fail |
| [D](results/step8/D.png) | 8 | 2.32 (3.52) | 3.66 (7.38) | 1.268 ± 0.010 | Fail |

Likely cause: too few points, all on the near half, at a shallow angle from 1.27 m. More
constraints (far-side intersections, ChArUco intrinsics, a higher camera) should bring the
held-out error down; to be re-measured with the two-camera recording.

The PNGs are half size. Yellow traces the projected court and both posts, magenta rings
mark observations. The left cap is clipped in A and hidden by netting in D. The mesh obscures
far-side junctions, so only the seven near-side intersections and visible caps were used.
No points were dropped based on residuals. B's largest miss is the near left service corner.
Shallow angles make these intersections sensitive to small edge shifts.

**Limits.** In A the projected left post is
visibly to the right of the partly visible real post. Accuracy at the image edges or across the
net is unverified. The ± values are local one-standard-deviation estimates from the joint
Jacobian, assuming independent, equal-variance pixel errors. They exclude systematic errors
in lens model, paint, post positions and cap heights. Confidence remains null without independent
ground truth. Step 8 still needs a second height and a simultaneous second camera. Steps 9–11
need synchronized views of the same rally for two-view reconstruction and export.

### Reproduce from this directory

Use a clean Python 3.12 environment. The spike Dockerfile filters conflicting OpenCV wheels
requested by the pose packages. For CPU calibration and tests use just the dev requirements.

```bash
pip install -r requirements-dev.txt
python calibrate.py --samples /home/jerry/tennis-work/samples --strips keypoints/strips.json --out out/step8
python calibrate.py --samples /home/jerry/tennis-work/samples --points-dir results/step8 --out out/replay
```

The first command after installation refines the checked-in manual selections and writes
one keypoint JSON per setup. The second reuses saved points. To replace a point, copy the
JSONs, change its entry to e.g. `{"xy": [u, v], "method": "click"}` with native pixel coordinates
from the top left, and pass that directory to `--points-dir`. Omit invisible points. The manifest
maps setups to files. The decoder reads one image at a time and records the decoded PTS relative
to video stream start, verifying it again for the overlay. A uses 5005 ms to avoid a player at
the baseline, B–D use 0 ms.

### Geometry, refinement and fit

- [ITF Rules of Tennis, rule 1](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf#page=5)
  measures from outside paint edges. Each clip uses net centre at ground level as origin,
  +x to the right looking from the near end, +y towards the far baseline, +z up, in metres.
  Align the ends explicitly before combining opposite views. Post cap centres model the nominal
  1.07 m cable height at 0.914 m beyond each doubles sideline.
- Each strip in `keypoints/strips.json` is `[x0,y0,x1,y1,polarity]`, ordered along the increasing
  major axis. Along the other axis, +1 selects a rising red-channel edge, −1 falling, 0 the midpoint
  of both edges on the centre service line. Fit subpixel gradient peaks within ±5 px with a
  robust straight line, then intersect lines. For caps, intersect the top with both sides and
  take the midpoint. `strip_rms_px` measures scatter about each fitted line, separate from
  calibration error.
- Initialize each pose with `solvePnP`. Refine a centred, square-pixel initial camera with
  `calibrateCamera` using B and C. Using just one off-plane point in OpenCV's initialization
  gave below-ground cameras for A and D. SciPy then jointly minimizes all 34 point residuals
  over four poses and shared f, cx, cy, k1, k2. For a measured ChArUco lens, pass
  `fixed=(K, dist)` to `calibrate` for pose-only fitting. No ChArUco footage was available.
- [results.json](results/step8/results.json) stores the shared matrix and OpenCV distortion
  (k1, k2, p1, p2, k3), parameter uncertainties, poses and per-point errors. Project a court
  point X using `R @ (X - position_m)` with `R = cv2.Rodrigues(rvec_rad)[0]`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use synthetic calibration data and need no GPU or real clips.

## Versions

`openvino` is pinned in `requirements.txt`. `torch`/`torchvision` come unpinned from the PyTorch
XPU index until the first GO run; pin them to the versions recorded in `env_check.json` then.
