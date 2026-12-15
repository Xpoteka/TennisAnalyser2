# Tennis Analyser – Roadmap

Current phase: **0**

Rule: only the current phase is in scope. Later phases are context, not tasks.
Every phase ends with something I can use on my phone, plus tests.

---

## Phase 0 – Foundations & GPU spike (2D + 3D)
**Part A – skeleton**
- [x] Repo skeleton: `backend/`, `frontend/`, `analyzer/`, `compose.yaml` (Postgres, SeaweedFS).
- [x] Health endpoint in backend, frontend page calling it, analyzer `/health`.

**Part B – 2D spike** (plan: *Phase 0 GPU spike plan*, code in `analyzer/spike/`)
- [x] Step 1 – environment check on the B70 in Docker on TrueNAS
- [ ] Step 2 – sample clips (4K60, both cameras, ≥ 2 heights) and labels (`analyzer/spike/LABELING.md`)
  - [x] 4 clips from 2026-10-04 (one camera, 4 positions, one low height) in Nextcloud
    `Dokumente/Tennis/Aufnahmen/Samples/` with `samples.json` (label ranges)
  - [x] labels – 1,583 ball points and 190 skeletons in `/mnt/HDDs/tennis/labels/`; how they were made: `analyzer/spike/LABELING.md`
  - [ ] two-camera recording (simultaneous, both net posts visible, second height) – needed for part C
- [x] Step 3 – pose runs (YOLO11-Pose, RTMPose; XPU + OpenVINO)
- [x] Step 4 – ball runs (WASB, TrackNetV2, YOLO baseline)
- [x] Step 5 – benchmark sweep, parity check, CPU baseline (`analyzer/spike/results/step5/`)
- [x] Step 6 – accuracy, reliability curves, coverage at 95% precision (`analyzer/spike/results/step6/`)
- [x] Step 7 – `RESULTS.md` and decision entry: pose gates pass (RTMPose x); ball coverage gate
  fails in 2D (16% vs 60%), re-measured in step 9 with two views

**Part C – 3D spike** (plan: `docs/spike-3d.md`)
- [ ] Step 8 – calibrate both cameras from the court; reprojection error per camera
  - [x] single-camera version on the 4 sample setups (`results/step8/`): held-out median 1.9–4.0 px,
    A passes, B–D miss the 3 px gate; to be re-measured with the two-camera recording
- [ ] Step 9 – 3D ball: triangulate + physics fit on one rally, with sub-frame offset
- [ ] Step 10 – 3D body: SAM 3D Body / GVHMR / NLF on XPU, then two-view fit on the near player
- [ ] Step 11 – export one rally as GLB, open it in a throwaway three.js page

**Done when:** `docker compose up` starts everything; 2D spike gates pass or have a written reason;
one rally is reconstructed in 3D with measured reprojection error; decisions written to `decisions.md`.

## Phase 1 – Sessions, upload, playback
- Create / list / open sessions (mobile-friendly, PWA).
- Upload one or more videos per session (presigned S3 multipart, resumable).
- FFmpeg: metadata, HLS (hardware encode on the Arc), thumbnail.
- Video player with HLS. Job table + SSE progress skeleton.

**Done when:** I create a session on my phone, upload a 4K60 video of several GB, and play it back.

## Phase 2 – Multi-camera timeline
- Order split clips via metadata (PTS-based).
- Coarse sync via audio cross-correlation (offset + uncertainty).
- One session timeline, angle switch without losing position.
- Manual offset nudge in the UI.

**Done when:** both cameras of the same rally play in sync (±1 frame) and switching keeps position.

## Phase 3 – Court & cameras in 3D
- Court keypoint detection, camera calibration (intrinsics + pose) per camera per session.
- Player detection/tracking, cross-view identity via court position, session type.
- First 3D view: court + both camera frustums + players as ground-plane markers.
- Overlay: projected court lines on the video (calibration check you can see).

**Done when:** projected court lines sit on the real lines (≤ 3 px median at 4K) in every sample
session; player count correct.

## Phase 4 – 3D ball
- 2D ball detection per view (spike winner, fine-tuned on own labels if needed).
- Triangulation + physics fit per flight, sub-frame camera offset, hits and bounces.
- Ball speed, bounce markers with error radius, in/out with confidence.
- 3D replay: ball trail on the court; ball overlay projected onto video.

**Done when:** on a labeled set, bounce position within 15 cm for ≥ 90% of shown bounces, and no
ball shown where none was visible.

## Phase 5 – 3D players
- 2D keypoints per view (spike winner), 3D body recovery, two-view fitting, temporal smoothing.
- GLB export per rally; 3D replay with both players, ball and court, synced to the video.
- Skeleton overlay = 3D body projected onto each video.

**Done when:** projected 3D wrists/elbows meet the 2D PCK gate from the spike for the near player,
and a full rally replays in 3D on my phone.

## Phase 6 – Shots
- Shot detection from 3D hand–ball proximity + ball direction change + audio.
- Shot classification on 3D features (start labeling own clips here).
- Event list: click → jump in video and 3D. Uncertain results flagged. Correction UI.

**Done when:** shot type ≥ 95% correct on a labeled test set; every shot links to its timestamp.

## Phase 7 – Statistics
- Per player: shot counts by type, avg/max speed, spin estimate, distance covered, court heatmap,
  bounce/placement maps.
- Training vs. match detection.

**Done when:** stats page per session and per player.

## Phase 8 – Technique feedback
- 3D joint-angle and timing metrics per shot; rule-based feedback (good/bad per aspect).
- Per-shot 3D viewer with slow motion, ghost comparison against my own best shot of the same type.

**Done when:** clicking a shot shows its 3D animation with at least 3 technique metrics.

## Phase 9 – Match reconstruction
- Point detection, score state machine using 3D bounces, score overlay.

**Done when:** score correct for a recorded set, uncertain points flagged.
