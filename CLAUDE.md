# Tennis Analyser

See `docs/architecture.md`, `docs/roadmap.md`, `docs/decisions.md` (and `docs/spike-3d.md` during Phase 0).
Only work on the **current phase** in roadmap.md.

## Stack
- `backend/` – Java 25, Spring Boot 4, Maven, PostgreSQL 18, Flyway, Spring Data JPA
- `frontend/` – React 19, TypeScript, Vite, Tailwind 4, TanStack Query/Router, hls.js, Uppy, React Three Fiber + drei
- `analyzer/` – Python 3.13, uv, FastAPI, pydantic v2, PyTorch (XPU) / OpenVINO, PyAV, pyarrow
- Infra – Docker Compose on TrueNAS: Postgres, SeaweedFS (S3). Job queue = Postgres table.
- GPU – Intel Arc Pro B70 (`/dev/dri` passed through). No CUDA.

## Commands
- All services: `docker compose up -d`
- Backend: `cd backend && ./mvnw test` / `./mvnw spring-boot:run`
- Frontend: `cd frontend && npm run dev` / `npm test` / `npm run lint`
- Analyzer: `cd analyzer && uv run pytest` / `uv run uvicorn app.main:app --reload`
- Spike: see `analyzer/spike/README.md`

## Rules
- Plan first, then implement. Ask if requirements are unclear.
- Small steps. Every feature has tests; run them before saying "done".
- Ask before adding a dependency.
- No speculative features from later phases.
- Analyzer: every result carries a calibrated `confidence`; 3D values also carry a metric uncertainty.
  Never fill gaps with guesses.
- Analyzer never writes to Postgres; it reports to the backend API.

## Backend conventions
- Constructor injection only.
- DTOs as records; entities never leave the service layer.
- Schema changes only via Flyway migrations.
- Package by feature (`session`, `video`, `camera`, `analysis`, …).

## Frontend conventions
- Mobile-first layouts.
- Function components + hooks; API calls in `src/api/`, server state via TanStack Query.
- Overlays drawn on canvas as projections of 3D data, never baked into video.
- 3D scenes loaded as GLB; session timeline drives both video and 3D.

## Analyzer conventions
- One module per pipeline stage, typed input/output (pydantic).
- Each stage runnable standalone on a file in `samples/`.
- 3D data in the court frame: origin at net centre on the ground, x across, y along, z up, meters.
- Use video PTS for time, never frame index × fps.
- Check Intel Arc compatibility (no `torch.cuda`, no custom CUDA ops) before adopting a model.
