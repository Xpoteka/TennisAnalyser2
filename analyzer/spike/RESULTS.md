# Phase 0 – 2D spike results

Date: 2026-12-16. Hardware: Intel Arc Pro B70 in Docker on TrueNAS. Clips: the four 2026-10-04 samples
(4K59.94, one phone, four positions A–D, **one camera height**). Labels: 1,583 ball points over
4 × 500 frames and 190 skeletons on 95 frames (`LABELING.md`). Speed and parity: `results/step5/`.
Accuracy and calibration: `evaluate.py`, raw numbers and reliability plots in `results/step6/`.

## Verdict

| Gate (spike plan) | Measured | |
| --- | --- | --- |
| Ball: coverage at 95% precision ≥ 60% of visible-ball frames | best 16% (WASB 1024), 11% (WASB 512) | **fail** |
| Ball: invented balls ≤ 1% of no-ball frames at confidence 0.95 | 0.0% (WASB 1024), 1.0% (WASB 512) | pass |
| Near player: PCK on wrists + elbows ≥ 90% | 98% (RTMPose x); 92% on the hand-made skeletons only | pass |
| Near player: coverage at 95% precision ≥ 80% | 93% shown, 99.4% of them correct (RTMPose x) | pass |
| Runtime parity: XPU vs OpenVINO ≤ 2 px on average | 0.7 px (YOLO11-pose x), 1.1 px (m) mean | pass |
| GPU runs in the container | step 1, steps 3–5 | pass |

**Pose: RTMPose x** (YOLO11x person detector, RTMPose body7 x, OpenVINO on the GPU, 26 FPS end to end).
**Ball: WASB at 1024 px on OpenVINO** is the best candidate, but **no ball model passes the coverage
gate** – see "Why the ball gate fails". Decision entry: `docs/decisions.md`, 2026-12-16.

## How it was measured

- **Split.** The calibration half fits isotonic regression from raw score to P(correct); the test half,
  never seen by the fit, reports coverage and invented balls.
  Ball: alternating 50-frame blocks per clip (neighbouring frames are near-duplicates). Pose: alternating
  label frames (1 s apart). All four clips are pooled per model; per-clip numbers are in `results.json`.
- **Ball correct** = within 12 px of the label at 3840×2160 (TrackNet's 4 px at 1280×720, scaled);
  24 px also reported. Raw score = heatmap peak (WASB, TrackNetV2) or box score (YOLO).
- **Pose correct** = PCK@0.1: within 10% of the labelled player's size (longer side of the keypoint
  box; close to a per-keypoint OKS of 0.5). PCK@0.05 also reported. A player the model misses counts
  all its keypoints wrong. Near/far = the larger/smaller labelled player in a frame.
- **Coverage at 95% precision** = share of labelled items whose calibrated confidence is ≥ 0.95 on the
  test half, with the precision those shown items actually reach. "Oracle" picks the best raw-score
  threshold on the test half itself – an upper bound, not an honest number.
- **Per camera height:** only one height exists, so every number is for that one low position.

## Ball (pooled A–D, 1,583 visible-ball frames, 417 no-ball frames)

| Model, runtime, input | Precision | Recall | F1 | Recall @24 px | Ball on no-ball frames (raw) | Coverage @95% (shown precision) | Invented @0.95 | Oracle coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WASB, OpenVINO, 1024 | 0.82 | 0.45 | 0.58 | 0.48 | 16% | **16%** (0.99) | **0.0%** | 25% |
| WASB, XPU/OpenVINO, 512 | 0.68 | 0.53 | 0.60 | 0.57 | 40% | 11% (0.92) | 1.0% | 6% |
| TrackNetV2, XPU/OpenVINO, 512 | 0.68 | 0.45 | 0.54 | 0.49 | 35% | 0.6% (1.00) | 0.0% | 0.6% |
| YOLO11x "sports ball", 1280 | 0.41 | 0.39 | 0.40 | 0.40 | 53% | 0.6% (0.40) | 0.0% | 0.1% |

XPU and OpenVINO give identical ball results (step 5 parity). WASB 512 fp16 and the CPU baseline only
ran on A, C, D and match WASB 512 fp32 there. Per clip (WASB 1024 / WASB 512, at 12 px):

| Clip | Visible / no-ball frames | Precision | Recall | Ball on no-ball frames |
| --- | --- | --- | --- | --- |
| A | 491 / 9 | 0.91 / 0.90 | 0.72 / 0.81 | 6 of 9 / 7 of 9 |
| B | 384 / 116 | 0.89 / 0.85 | 0.36 / 0.45 | 3% / 5% |
| C | 493 / 7 | 0.98 / 0.91 | 0.38 / 0.50 | 0 / 1 |
| D | 215 / 285 | 0.28 / 0.07 | 0.19 / 0.11 | 21% / 53% |

### Why the ball gate fails

1. **Balls lying still on court.** In D a second ball lies on the court near the right edge for the
   whole clip, and a spare ball is held in hand. They are real balls but not the ball in play, so they are
   not labelled. Every model reports them: all 59 of WASB 1024's balls on D's no-ball frames and 39 of
   its 43 wrong spots on D sit on that floor ball. This is most of D's failure and most of the
   pooled "ball on no-ball frames".
2. **Low recall on the far half of the court** (B, C: 36–50%). At these camera positions the ball is
   2–4 px wide at the far baseline and is lost after down-scaling to 512 or 1024 px.
3. **Scores barely separate right from wrong.** Raw WASB peaks of 0.75–0.85 are right only 50–75% of
   the time, so the calibrated confidence reaches 0.95 only for the top band of peaks – 11–16% of frames.

Nothing here is a runtime or GPU problem. What would change it is information a single view does not
have: whether a detection moves like a ball in flight, and whether the second camera sees it at the
same 3D point. That is exactly the 3D ball step (step 9: triangulation and physics fit). The ball
coverage gate is therefore re-measured on 3D-consistent detections in step 9, with WASB 1024 as input.

## Pose (pooled A–D, 95 frames, 1,613 near and 1,615 far keypoints)

| Model, runtime | Near: wrists + elbows PCK@0.1 / @0.05 | Near: all | Far: wrists + elbows PCK@0.1 / @0.05 | Far players missed | Near arms coverage @95% (shown precision) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTMPose x, OpenVINO** | **0.98 / 0.97** | 0.99 | **0.99 / 0.98** | 0 of 95 | **93% (0.99)** | 26.4 |
| RTMPose m, OpenVINO | 0.97 / 0.95 | 0.99 | 0.99 / 0.96 | 0 | 85% (0.99) | 29.9 |
| RTMPose m, CPU | 0.97 / 0.95 | 0.99 | 0.98 / 0.96 | 0 | 94% (0.99) | 0.7 |
| YOLO11-pose x, XPU | 0.97 / 0.94 | 0.99 | 0 | **95 of 95** | 100% (0.96) | 34.8 |
| YOLO11-pose m, XPU | 0.97 / 0.91 | 0.99 | 0 | **95 of 95** | 100% (0.95) | 60.9 |

- **YOLO11-pose never finds the far player** (about 130 px tall at 4K, 45 px at its 1280 input).
  It reports exactly one person per frame. The YOLO11x *detector* in front of RTMPose does find the
  far player every time.
- RTMPose m on OpenVINO vs CPU differ only in calibration (85% vs 94% coverage): 183 test keypoints,
  so a handful of points move the isotonic step across 0.95. Treat coverage as ±10 points.
- Near-player arms per clip (RTMPose x): A 0.97, B 0.99, C 1.00, D 0.99.
- **Jitter** (600 consecutive frames of A; RMS distance of a keypoint from the midpoint of its two
  neighbours, % of box size, median over 15-frame windows): RTMPose x 0.23% standing / 0.33% all
  windows for the near player, 0.87% / 0.68% far; YOLO11-pose x 0.55% / 0.61% near. On a 450 px tall
  near player 0.3% is about 1.4 px. Only 2–4 near-player windows were standing, so the "standing"
  figure is thin; "all" includes real motion and is an upper bound.

### Label bias

All but 9 skeletons started as ViTPose+ large pre-labels, and in B and D no point was moved
(`LABELING.md`). A top-down model like RTMPose is likely to agree with ViTPose where both are wrong.
On only the 9 hand-made skeletons (A, 153 keypoints) RTMPose scores PCK@0.1 0.94 (all) and 0.92–0.94
(wrists + elbows, 36 points) instead of 0.98–0.99. That is still above the 90% gate, but with little
margin and few points. ViTPose itself cannot be evaluated against labels it produced; it was never in
the speed sweep either. No keypoint is flagged occluded, so the plan's visible/occluded split is not
possible.

## Limits

- One camera height, one phone, one session, outdoor daylight. The plan asks for ≥ 2 heights; the
  two-camera recording (roadmap step 2) adds the second height and the gates are re-run then.
- Clip B was not marked for ball runs in `samples.json`; its six GPU ball runs were made separately with
  the same image and settings (WASB 1024 needed a second attempt after the intermittent OpenVINO
  `USM … error -5` allocation failure seen in step 5).
- Calibration is fitted on 250 frames per clip of the same session it is tested on. Expect it to shift on
  new footage; the analyzer must refit or validate it per camera setup before showing 0.95 as a fact.
