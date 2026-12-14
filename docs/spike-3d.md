# Phase 0, part C – 3D spike plan

Extends the *Phase 0 GPU spike plan* (2D pose and ball on the Arc Pro B70). Same setup: TrueNAS,
analyzer image with the B70 passed through, 4K60 footage from one camera behind each baseline,
accuracy decides, FPS is only recorded. Spike code goes in `analyzer/spike/`, not pipeline modules.

The question: **can we build a metric 3D scene of one rally (court, both cameras, ball, near player's
body) on the B70, and how accurate is it?**

Out of scope: racket pose, shot classification, training or fine-tuning, production code.

## Step 8 – Camera calibration from the court
- Inputs: one frame per camera, court keypoints (hand-clicked first; a detector later in Phase 3).
- Known 3D points: ITF court corners and line intersections (z = 0) plus net-post tops (z = 1.07 m).
  The net posts are off the ground plane, which pins down focal length.
- Intrinsics: preferred from a one-time ChArUco calibration per phone + lens + 4K mode; compare with
  self-calibration from court + net alone.
- `cv2.solvePnP` (then refine with `cv2.calibrateCamera` using the intrinsics as a guess).
- **Measure:** reprojection error (px) of all court points, both cameras, ≥ 2 camera heights.
- **Gate:** median ≤ 3 px at 4K.

## Step 9 – 3D ball on one rally
- Inputs: 2D ball tracks from step 4 (best model) for both cameras, the calibrations from step 8,
  the audio offset.
- Split each view's track into flights at direction changes (hits, bounces).
- Per flight, fit initial position, velocity and spin under gravity + drag + Magnus to the 2D
  observations of **both** views (least squares on reprojection error, `scipy.optimize`). The camera
  time offset is one extra free parameter shared by the whole rally.
- Flights seen by one camera only: same fit, monocular; report their larger uncertainty separately.
- **Measure:** reprojection residual per view, solved sub-frame offset vs. audio offset, bounce points
  against hand-marked bounce positions on the court (from the video), speed against a radar or a
  known serve speed if available.
- **Gate (proposed):** bounce error ≤ 15 cm median on two-view flights; offset solution stable
  (± 2 ms) across rallies of the same recording.

## Step 10 – 3D body of the near player
Candidates (all to be checked for `torch.cuda` / custom CUDA ops first):

| Model | What it gives | Why test it | Licence |
|---|---|---|---|
| SAM 3D Body (Meta, CVPR 2026) | single-image full-body mesh (MHR), promptable with 2D keypoints/boxes | newest, robust to unusual poses, can take our 2D keypoints as prompts | SAM License (commercial use allowed) |
| GVHMR (SIGGRAPH Asia 2024) | world-grounded SMPL-X motion from video | temporally smooth, gravity-aware | check repo |
| NLF (NeurIPS 2024) | 3D keypoints / body from images, many skeleton formats | very robust 3D localization, light | check repo |
| PromptHMR (2025) | mesh recovery with box/keypoint prompts | alternative to SAM 3D Body | check repo |

Then a **two-view fit**: initialize from the best single-view result, optimize body pose + shape so
its joints reproject onto 2D keypoints in both cameras (weighted by keypoint confidence), with a
smoothness term over time and foot–ground contact. PyTorch on XPU, plain autograd.

- **Measure:** 2D PCK of reprojected joints on the 2D pose test set (near and far player),
  joint jitter on a standing player, bone-length stability, FPS.
- **Gate (proposed):** reprojected near-player wrists/elbows reach the same PCK ≥ 90% as the 2D gate.

## Step 11 – Scene export and view
- Write one rally as GLB: court geometry, two camera frustums, ball path, near player as a rigged
  mesh with an animation clip.
- Open it in a throwaway three.js page (or https://gltf-viewer.donmccurdy.com) to check scale,
  orientation and timing by eye.

## Decision output
A `decisions.md` entry for: calibration method, 3D ball method, 3D body model + body format
(MHR or SMPL-X), runtime per model.

## Extra dependencies to approve
`scipy` (fitting), `opencv-contrib-python-headless` (ChArUco), `pygltflib` or `trimesh` (GLB export),
the chosen 3D body model's code and weights (vendored into `third_party/` with licence), and
`smplx` or the MHR package for the body model.
