# Tennis Analyser – Decisions

Short log. Newest first. Format: date – decision – reason.
Entries marked *(pending spike)* are the working plan until the Phase 0 spike confirms or replaces them.

- 2026-12-15 – **3D-first analysis**: the core output is a metric 3D scene (court frame, both players as
  body models, ball as a 3D trajectory); 2D overlays are projections of it – true joint angles, real
  ball speed and bounce points, view-independent shot features, free-camera replay.
- 2026-12-15 – Cameras are calibrated from the court itself (ITF dimensions + net posts), both into one
  court frame – no extra calibration hardware on court; intrinsics once per phone via ChArUco.
- 2026-12-15 – Sub-frame camera sync is solved inside the 3D ball fit; audio gives only the coarse
  offset – phones aren't frame-locked and 8 ms is ~40 cm of ball travel.
- 2026-12-15 – 3D ball = 2D detection per view + triangulation + physics fit (gravity, drag, Magnus) per
  flight – physics gives speed, spin and bounces, and bridges gaps only between real observations.
- 2026-12-15 – 3D body = single-view mesh recovery as initialization + two-view fit to 2D keypoints
  *(pending spike: SAM 3D Body vs GVHMR vs NLF vs PromptHMR)*.
- 2026-12-15 – Body model: MHR preferred, SMPL-X fallback *(pending licence check and spike)* – MHR has
  an industry-friendly licence; SMPL-X is non-commercial.
- 2026-12-15 – 3D delivered as GLB (rigged template + animation clips, meshopt), per-frame data as
  Parquet – a rally stays a few MB and the browser animates it.
- 2026-12-15 – Object storage: SeaweedFS instead of MinIO – MinIO community edition is in maintenance
  mode with no published images; SeaweedFS is Apache-2.0 and S3-compatible.
- 2026-12-15 – Job queue is a Postgres table (`SKIP LOCKED`), analyzer claims jobs over HTTP; no RabbitMQ
  – one fewer service, batch volume is tiny, keeps "analyzer never writes Postgres".
- 2026-12-15 – Stack refresh: Java 25 + Spring Boot 4, PostgreSQL 18, Python 3.13 + uv, React 19 +
  Vite + Tailwind 4 + TanStack Query/Router, Uppy for uploads – current LTS/major versions at project start.
- 2026-10-30 – Analysis is batch, not real-time – much simpler, real-time not needed.
- 2026-10-30 – No LLM in the analysis path; every result has a confidence, uncertain results are flagged – avoid hallucination, target ≥95% on displayed facts.
- 2026-10-30 – Overlays rendered client-side from data, not burned into video – toggleable, smaller storage, reusable data.
- 2026-10-30 – Python for computer vision, Spring Boot owns API and persistence – CV ecosystem is Python; analyzer never writes to Postgres.
- 2026-10-30 – Multi-angle sync via audio cross-correlation – ball hits are sharp, reliable markers. *(2026-12-15: now coarse sync only, see above.)*
- 2026-10-30 – Self-hosted, local GPU (Intel Arc Pro B70 on TrueNAS) – to be validated in Phase 0 spike.
