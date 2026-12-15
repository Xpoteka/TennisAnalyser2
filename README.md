# TennisAnalyser2

Self-hosted tennis analysis from your own video. Film a session with two phones, one behind each
baseline, upload it from your phone, and get back a **3D reconstruction** of every rally: both
players as animated 3D bodies and the ball's real 3D flight on a metric court. Shots, speeds,
bounces, statistics, technique feedback and (later) the score are all measured from that 3D scene.

> **Status:** Phase 0 – skeleton (health checks only) and GPU spike scripts in `analyzer/spike/`.

## Run it

```bash
cp .env.example .env        # set DB_PASSWORD
docker compose up -d --build
# open http://<host>:8090 – shows backend and database status
```

On TrueNAS the stack runs as the custom app `tennis-analyser-app`, built from
`deploy/truenas-compose.yaml` with the images CI publishes from `main` (`service-images.yml`).

## What it will do

- **3D replay** of each rally in the browser: free camera, slow motion, synced with the videos.
- **Overlays** on the video (skeleton, ball, court lines), projected from the 3D scene, toggleable.
- **Shots**: detection and type (forehand, backhand, serve, volley, …), each linked to its moment.
- **Ball**: speed, spin estimate, bounce points with in/out and an error radius.
- **Stats**: per player shot counts, speeds, distance covered, heatmaps, placement maps.
- **Technique**: true 3D joint angles and timing per shot, with rule-based feedback.
- **Score** reconstruction for matches.

### No guessing
No LLM in the analysis path. Every value has a calibrated confidence (and 3D values a metric error).
Anything below 95% is shown as *uncertain*, never as fact. A missing ball stays missing. You can
correct results; corrections become training data.

## How it works

```
2 phones (4K60, behind each baseline)
        │ upload
        ▼
  sync (audio, then sub-frame) ─► calibrate cameras from the court lines
        │
        ▼
  2D per view: players, keypoints, ball
        │
        ▼
  3D fusion in one court frame
    ├─ ball: triangulation + physics fit (gravity, drag, spin)
    └─ players: 3D body recovery + two-view fitting
        │
        ▼
  shots · stats · technique · score  ──►  web app (video + overlays + 3D replay)
```

Details: [docs/architecture.md](docs/architecture.md).

## Stack

| Part | Tech |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind 4, TanStack Query/Router, hls.js, Uppy, React Three Fiber |
| Backend | Java 25, Spring Boot 4, Maven, PostgreSQL 18, Flyway |
| Analyzer | Python 3.13, uv, FastAPI, PyTorch (XPU), OpenVINO, PyAV, Parquet |
| Storage | SeaweedFS (S3 API) for video, per-frame data and GLB scenes |
| Hardware | Intel Arc Pro B70 on TrueNAS, everything in Docker Compose |

Model candidates (decided by the Phase 0 spike): YOLO11-Pose / RTMPose / ViTPose for 2D keypoints,
WASB / TrackNet for the ball, SAM 3D Body / GVHMR / NLF / PromptHMR for 3D bodies.

## Roadmap

| Phase | Goal | Done when | Status |
|---|---|---|---|
| 0 | Foundations & GPU spike (2D + 3D) | stack starts; one rally reconstructed in 3D on the B70; decisions written | **in progress** |
| 1 | Sessions, upload, playback | upload a multi-GB 4K60 video from my phone and play it | |
| 2 | Multi-camera timeline | both cameras play in sync, angle switch keeps position | |
| 3 | Court & cameras in 3D | projected court lines sit on the real lines (≤ 3 px) | |
| 4 | 3D ball | bounces within 15 cm; no invented balls | |
| 5 | 3D players | full rally replays in 3D on my phone | |
| 6 | Shots | shot type ≥ 95% correct on a labeled set | |
| 7 | Statistics | stats page per session and player | |
| 8 | Technique feedback | each shot: 3D animation + ≥ 3 technique metrics | |
| 9 | Match reconstruction | score correct for a recorded set | |

Phase 0 progress: 2D spike steps 1, 3, 4 done (env check, pose runs, ball runs); next are labels,
benchmark, evaluation, then the [3D spike](docs/spike-3d.md). Full roadmap: [docs/roadmap.md](docs/roadmap.md).

## Recording guidelines

- Two cameras, one behind each baseline, elevated, on tripods, fixed zoom, main lens.
- **4K at 60 fps.** Both cameras must see all four court corners and both net posts.
- Start both recordings before the first rally; one clap in view of both helps sync.

## Repository

```
analyzer/spike/   Phase 0 spike: env check, pose and ball runs, Docker image (CI → ghcr.io)
docs/             architecture, roadmap, decisions, 3D spike plan
backend/          (Phase 0A) Spring Boot API
frontend/         (Phase 0A) React app
```

Running the spike on TrueNAS: [analyzer/spike/README.md](analyzer/spike/README.md).

## Licences of note

Private, non-commercial project. Ultralytics is AGPL-3.0, SMPL-X is non-commercial, SAM 3D Body uses
the SAM License; check each before any public release. See [LICENSE](LICENSE) for this repository.
