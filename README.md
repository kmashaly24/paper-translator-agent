# Paper Translator Agent

Stateful human-in-the-loop research paper translator and explainer. The FastAPI pipeline uses a Gemini/OpenAI LLM factory, shared prompt templates, **Supabase Postgres** for jobs and LangGraph checkpoints, and **Supabase Storage** for every PDF, Markdown file, and figure.

Each job row stores the bucket name and object keys. `job_assets` links `job_id` to `storage_bucket` + `object_key`, so the database and the bucket stay connected.

## What the pipeline does

- Upload a paper PDF through a presigned Supabase Storage URL
- Parse the PDF to Markdown, extract figures, and store images under `jobs/{job_id}/`
- Extract atomic prerequisites and pause for known/unknown review
- Generate four translation styles and pause for style selection
- Translate section by section with glossary + explanations for unknown terms
- Render an RTL-aware Arabic PDF and return a presigned download URL
- Persist HITL decisions, glossary entries, worker idempotency, and bucket object keys in Supabase

## Project layout

Application code lives in `src/`, following a layered layout:

- `src/main.py` creates the FastAPI app and wires runtime dependencies
- `src/routes/` holds HTTP endpoints and request/response schemes
- `src/controllers/` holds job and translation orchestration
- `src/models/` holds job, asset, and worker-task persistence
- `src/stores/` holds LLM and storage providers
- `src/helpers/` holds config, tracing, and runtime construction
- `src/tasks/` holds Celery tasks
- `src/utils/` holds PDF, sanitizer, and metrics helpers
- `docker/` holds the Dockerfile, Compose stack, nginx, Prometheus, and Grafana

## Prerequisites

- Python 3.12+
- Docker, if you want Redis, nginx, or the full Compose stack
- A Gemini API key, or an OpenAI-compatible key if `LLM_PROVIDER=openai`
- A Supabase project with:
  - Postgres database
  - Storage S3 protocol enabled
  - A private bucket, for example `translator`
  - Server-side S3 access key ID and secret
  - Service role key for PostgREST
- Playwright Chromium for PDF rendering
- Optional LangSmith API key for tracing and debugging

## Supabase setup

1. Open the Supabase SQL editor and run `sql/phase3_supabase.sql`.
2. Copy these values into `.env`:
   - `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` from **Project Settings -> API Keys**. Use the secret key (`sb_secret_...`) or the legacy `service_role` key.
   - `DATABASE_URL` from **Project Settings -> Database -> Connection string (URI)**
   - Storage endpoint, region, S3 keys, and bucket name from **Storage settings**
3. Prefer the session pooler URI on port `5432`. Direct `db.<project-ref>.supabase.co` hosts are often IPv6-only. The app adds `sslmode=require` for Supabase hosts.

`DATABASE_URL` is used by the LangGraph Postgres checkpointer. Job metadata, assets, HITL history, glossary rows, and worker tasks go through the Supabase REST API with the service role key. Both point at the same Supabase project, and every stored object key is recorded against `SUPABASE_STORAGE_BUCKET`.

You can also apply the schema with Alembic after `DATABASE_URL` is set:

```powershell
$env:PYTHONPATH="src"
alembic -c src/models/db_schemes/translator/alembic.ini upgrade head
```

## Local setup

```powershell
cd C:\Users\USER\Documents\paper-translator-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
copy .env.example .env
```

Fill `.env` with model, Supabase database, and Storage values.

## Run Redis, API, and worker

```powershell
docker run --name translator-redis -p 6379:6379 -d redis:7
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH="src"
uvicorn main:app --reload --host 127.0.0.1 --port 8000
celery -A celery_app.celery_app worker --loglevel=info --pool=solo
```

Open `http://127.0.0.1:8000/docs`.

## Docker

```powershell
copy .env.example .env
# fill .env, including DATABASE_URL, SUPABASE_SERVICE_ROLE_KEY, and DOCLING_PARSE_URL
docker compose --env-file .env -f docker/docker-compose.yml up -d --build
```

Compose starts `nginx`, `api`, `worker`, `redis`, `prometheus`, and `grafana`. PDF parsing is done by the remote Docling service at `DOCLING_PARSE_URL`, so the image does not download Docling models and does not use a GPU.

Prometheus scrapes `PROMETHEUS_SCRAPE_TARGET` at `METRICS_PATH` and is published on `PROMETHEUS_PORT` (`http://127.0.0.1:9090` by default). Grafana is published on `GRAFANA_PORT` (`http://127.0.0.1:3001` by default) and uses `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`. The Prometheus datasource and Paper Translator dashboard are provisioned automatically. Set `METRICS_ENABLED=false` to disable the API metrics endpoint.

nginx is the public entry point on `http://127.0.0.1:8080` and forwards requests to the FastAPI container. The API and worker read `.env` and override Redis URLs to `redis://redis:6379/...`. Supabase stays external: the containers talk to your Postgres database and Storage bucket.

Open `http://127.0.0.1:8080/docs` after Compose is up. Local uvicorn without Docker still uses `http://127.0.0.1:8000/docs`.

## Endpoints

- `GET /metrics`
- `GET /health`
- `GET /ready`
- `POST /jobs/upload-url`
- `POST /jobs/{job_id}/start`
- `GET /jobs/{job_id}/state`
- `GET /jobs/{job_id}/status`
- `POST /jobs/{job_id}/resume/prerequisites`
- `POST /jobs/{job_id}/resume/style`
- `GET /jobs/{job_id}/download`

`/health` is a liveness check. `/ready` checks the Supabase job store, Postgres checkpointer, Redis, and the Storage bucket.

## Tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

The unit and API tests mock Gemini, storage, PDF parsing, and PDF rendering. They use in-memory stores so they do not need a live Supabase project.

## Live smoke flow

1. `POST /jobs/upload-url`
2. `PUT` the PDF to `upload_url` with header `Content-Type: application/pdf`
3. `POST /jobs/{job_id}/start`
4. `GET /jobs/{job_id}/state` and review prerequisites
5. `POST /jobs/{job_id}/resume/prerequisites` with `known_ids`, `unknown_ids`, and optional `custom_unknown_terms`
6. `POST /jobs/{job_id}/resume/style` with `style_id`
7. `GET /jobs/{job_id}/download`

## Storage layout

```
jobs/{job_id}/source.pdf
jobs/{job_id}/source.md
jobs/{job_id}/images/fig_001.png
jobs/{job_id}/translated.md
jobs/{job_id}/output.pdf
```

Those keys are stored on `jobs` and `job_assets` together with `storage_bucket`.

## Security, Observability & Data Governance

- **API Authentication & Rate Limiting:** Leave `API_KEYS` empty for open local development, or set a comma-separated list of keys to require `X-API-Key` / `Authorization: Bearer <key>` on `/jobs/*` (health, readiness, and metrics routes remain accessible to internal probes). nginx applies `limit_req` on `/jobs/` and blocks external `/metrics` scraping.
- **Structured Logging:** API and Celery workers emit single-line JSON logs to stdout (`LOG_LEVEL=INFO`) automatically tagged with `job_id` for per-job correlation.
- **LangSmith Data Governance:** When `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is configured, LangSmith receives paper excerpts, prompts, and LLM outputs. For sensitive or unpublished manuscripts, disable tracing (`LANGSMITH_TRACING=false`) or redact payloads with `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`.
- **Checkpoint Retention:** Run `sql/checkpoint_cleanup.sql` periodically (e.g. via `pg_cron`) to prune LangGraph checkpoint tables for completed/failed jobs without affecting active HITL threads.
