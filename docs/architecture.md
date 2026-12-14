# Tennis Analyser – Architecture

## Goal
Self-hosted, mobile-friendly web app that turns uploaded tennis video (training or match) into a
**3D reconstruction** of the session: both players as animated 3D bodies and the ball as a 3D
trajectory, placed on a metric tennis court. Everything else (overlays, shots, speeds, bounces,
statistics, technique feedback, score) is derived from that 3D scene.

A session holds several videos (two camera angles, each possibly split into clips) that are merged
onto one session timeline.

### Why 3D instead of 2D
| Question | 2D answer | 3D answer |
|---|---|---|
| Elbow angle at contact | depends on where the camera stands | true joint angle in degrees |
| Ball speed | homography assumes the ball is on the ground | speed along the real 3D path |
| In or out | guessed from the ball's image position | bounce point on the court plane, with an error radius |
| Shot type | model must learn every camera angle | features are view-independent, so less training data |
| Replay | video only | free camera: watch the rally from any side |

## Core principle: no guessing
- Analysis is a pipeline of specialized models, geometry and physics. **No LLM in the analysis path.**
- Every value carries a calibrated `confidence` (0–1). Raw model scores are mapped to calibrated
  confidence per stage (isotonic regression or temperature scaling, fitted on labeled data).
- 3D values also carry a **metric uncertainty** (e.g. bounce point ± 12 cm, speed ± 4 km/h), taken
  from reprojection error and fit residuals.
- Below threshold (default 0.95 for displayed facts) → stored, shown as "uncertain", never as fact.
- Missing data stays missing: no interpolated ball, no invented joints. The physics fit may bridge a
  gap only when observations exist on both sides of it, and the bridged part is flagged.
- Users can correct results; corrections are stored and become training and calibration data.
- An LLM may only *verbalize* already computed metrics (optional, later).

## Recording setup (assumed)
- Two phones or cameras, **one behind each baseline**, elevated, on tripods, fixed zoom, main lens
  (no ultra-wide). Each player is the near player in one view.
- **4K at 60 fps**, both cameras. Camera height varies between sessions.
- Each camera sees all four court corners and the net posts. That is the calibration target.
- Same audio environment on both (an external mic helps sync, not required).

## System overview

```
React SPA (mobile-first, PWA)
   │  REST + SSE (job progress)
Spring Boot API ──────────────── PostgreSQL 18
   │                               sessions, videos, cameras, players, shots, points,
   │                               corrections, jobs (queue table)
   ├── SeaweedFS (S3 API)          originals, HLS, thumbnails, per-frame Parquet, glTF/GLB
   └── FFmpeg (VA-API/QSV)         probe, HLS transcode on the Arc GPU
          ▲
          │ claims jobs and reports results over HTTP
Python Analyzer (GPU worker, Intel Arc Pro B70)
   └── pipeline stages (below) → writes artifacts to S3, metadata to the API
```

All services run with Docker Compose on the TrueNAS host. Analysis is **batch** after upload, not
real-time.

## Components

### Frontend
- React 19 + TypeScript, Vite, Tailwind CSS 4, TanStack Query (server state) and TanStack Router.
- Installable PWA so uploads can start from the phone.
- Uploads: Uppy with S3 multipart via presigned URLs from the backend (resumable, large files).
- Video: HTML5 `<video>` + hls.js. Several players driven by one **session timeline**
  (session time ↔ per-video offset). Angle switch keeps session time.
- **2D overlays are projections of the 3D scene** into the active camera (using that camera's
  calibration), drawn on a `<canvas>` above the video. Toggleable, never burned into video. The
  overlay landing on the real player is also a visible check of the 3D result.
- **3D replay**: React Three Fiber + drei (three.js). A metric court, two skinned player meshes,
  the ball with its trail and bounce markers, scrubbed by the same session timeline as the video.
  Free orbit camera plus presets (camera A, camera B, broadcast, side, player POV).
- Event list: shots and points → click jumps to session time in video and 3D.

### Backend (Spring Boot)
- Java 25 (LTS), Spring Boot 4, Maven, Flyway, Spring Data JPA, virtual threads.
- Presigned S3 multipart uploads; FFmpeg for probe, HLS (fMP4/CMAF) and thumbnails, using the Arc
  GPU's hardware encoder through VA-API/QSV.
- **Job queue is a Postgres table** (`SELECT … FOR UPDATE SKIP LOCKED`), exposed to the analyzer
  over HTTP (claim, heartbeat, progress, complete). No RabbitMQ.
- Progress to the browser via Server-Sent Events.
- Owns all persistence; the analyzer never writes to Postgres directly.

### Analyzer (Python)
- Python 3.13, `uv` for dependencies, FastAPI (health/control), pydantic v2 stage contracts.
- PyTorch (XPU) for research models, OpenVINO for anything converted and fast. Runtime per model is
  decided by the Phase 0 spike.
- PyAV / FFmpeg with VA-API hardware decode (4K60 decode is a real bottleneck).
- Per-frame data as Parquet (pyarrow / polars), scenes as glTF binary (`.glb`) with meshopt compression.
- Each stage is a separate module with typed input/output, runnable standalone on a file in `samples/`.

## Analyzer pipeline

Stages 1–6 run per video; from stage 7 on, results are fused in one shared **court frame**
(origin at the centre of the net on the ground, x across, y along the court, z up, meters).

| # | Stage | Approach (candidates) | Output |
|---|---|---|---|
| 1 | Clip ordering | container metadata (creation time + duration), PTS-based (phones record VFR) | clip order per camera |
| 2 | Coarse sync | audio cross-correlation (ball hits are sharp markers) | offset per video, ±1 frame |
| 3 | Camera calibration | court-line + net-post keypoints → PnP with known ITF court dimensions; intrinsics from a one-time ChArUco calibration per phone/lens, or self-calibrated from court + net (non-planar points) | K, distortion, R, t per camera per session; reprojection error |
| 4 | Player detection & tracking | detector (YOLO11 / RF-DETR) + BoT-SORT, filtered to the court area | 2D player tracks |
| 5 | 2D keypoints | best spike model (RTMPose / YOLO11-Pose / ViTPose / Sapiens), Halpe-26 or whole-body to get feet | 2D keypoints + confidence per view |
| 6 | 2D ball detection | WASB / TrackNetV3 at high input resolution or court crop | 2D ball candidates per frame |
| 7 | Cross-view identity | match tracks between cameras by their position on the court plane | one ID per real player |
| 8 | **3D ball** | triangulate where both views see the ball; split into flights at hits and bounces; fit a physics model (gravity, drag, Magnus) per flight with the **sub-frame camera offset as a free parameter**; one-view stretches fitted monocularly with larger uncertainty | 3D trajectory, bounce points, hit points, speed, spin estimate |
| 9 | **3D players** | per-view human mesh recovery (SAM 3D Body / GVHMR / PromptHMR / NLF) as initialization, then **multi-view fitting** of the body model to 2D keypoints from both cameras with temporal smoothing and foot–ground contact | body model parameters per player per frame, in court frame |
| 10 | Session type | player count, ball origin, rhythm | ball machine / singles / doubles, training / match |
| 11 | Shot detection | 3D wrist/racket-hand near 3D ball + ball direction change + audio peak | shot events |
| 12 | Shot classification | sequence model on 3D joints + ball relation, trained on own labels | forehand / backhand / serve / volley / smash / … |
| 13 | Technique metrics | rules on 3D joint angles and timing (contact point vs body, knee bend, hip–shoulder separation, kinetic chain order) | metrics + good/bad flags with confidence |
| 14 | Score tracking | state machine over 3D events (serve, bounce in/out with uncertainty, faults) | points, games, sets |
| 15 | Scene export | court + skinned bodies + ball → GLB per rally and per shot | GLB in S3 |

Notes on the hard parts:
- **Sync precision.** The two phones are not frame-locked: up to 8 ms apart at 60 fps, which is
  ~40 cm of ball travel on a fast shot. Audio gives the coarse offset; the ball fit in stage 8 solves
  the remaining sub-frame offset (and can check it per rally for drift).
- **Far player.** Each player is near in one view. The near view drives body detail; the far view adds
  depth constraints. Confidence per joint comes from both.
- **Racket.** No racket 6-DoF pose at first; the hand is the contact proxy. A racket keypoint model is
  a later add-on, only if technique metrics need it.

## Body model and 3D format
- Preferred: **MHR** (Meta Momentum Human Rig, output of SAM 3D Body) – industry-friendly licence,
  decoupled skeleton and shape. Fallback: **SMPL-X** (non-commercial licence, fine for private use,
  widest model support). Licences are checked before adoption (see Risks).
- Stored per frame: pose + shape parameters and 3D joints (Parquet). Meshes are not stored per frame.
- Delivered to the browser as GLB: one rigged template mesh per player + animation clips (joint
  rotations), so a rally is a few MB, not one mesh per frame.

## Data model (core)
- `session` (id, date, type, type_confidence, status)
- `camera` (id, session_id, label, intrinsics, extrinsics, reproj_error_px, calib_confidence)
- `video` (id, session_id, camera_id, clip_index, storage_key, hls_key, duration_ms, offset_ms, offset_uncertainty_ms)
- `player` (id, session_id, label, side)
- `rally` (id, session_id, t_start_ms, t_end_ms, scene_key)
- `shot` (id, session_id, rally_id, player_id, t_ms, type, type_confidence, speed_kmh, speed_uncertainty, contact_xyz, metrics jsonb, gltf_key)
- `bounce` (id, rally_id, t_ms, x, y, radius_m, in_out, confidence)
- `point` (id, session_id, t_start_ms, t_end_ms, winner_player_id, score_after, confidence)
- `correction` (id, entity, entity_id, field, old_value, new_value, created_at)
- `job` (id, session_id, stage, status, claimed_by, heartbeat_at, progress, error)
- Per-frame data (2D keypoints, ball candidates, body parameters, 3D joints, 3D ball) lives in S3 as
  Parquet, not in Postgres.

## Risks
- **Intel Arc and research models.** Most 3D human models assume CUDA (custom ops, `pytorch3d`,
  `torch.cuda` calls). Each must pass an XPU/OpenVINO check before adoption (Phase 0, 3D spike).
- **Calibration from the court.** Bad corners (occlusion, low camera) give a bad 3D scene. The
  reprojection error is stored and gates everything downstream.
- **Opposite cameras.** Two cameras facing each other have a wide baseline (good for depth along the
  court) but the ball is often seen by only one of them (blocked by a player or out of frame).
- **Ball domain shift.** Pretrained trackers come from broadcast footage; fine-tuning on own labels is likely.
- **Compute.** 3D body fitting on 4K60 for a full hour is heavy. No time limit is set, but runtime is measured.
- **Licences.** Ultralytics = AGPL-3.0; SMPL/SMPL-X = non-commercial; SAM 3D Body = SAM License;
  MHR licence to verify from its own repository. All fine for private use; re-check before any release.
- **Object storage.** MinIO community edition is in maintenance mode (no images or binaries since late
  2025), so SeaweedFS is used instead.
