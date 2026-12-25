# Paper Translator Workflow

A deterministic, **Human-in-the-Loop (HITL)** LLM workflow for translating and enriching scientific papers—converting English academic PDFs into clean, publication-ready **Arabic (RTL) PDFs** with preserved figures, high-DPI tables, KaTeX-rendered math equations, consistent technical terminology, and inline explanations for unfamiliar prerequisite concepts.

Built with **FastAPI**, **Celery + Redis**, **LangGraph (Postgres Checkpointer)**, **LangSmith**, **Supabase (Postgres + S3 Storage)**, **Remote Docling**, **Playwright Chromium**, and **vendored KaTeX**.

> **Example Output & Benchmark:** See [`example/`](./example/README.md) for a side-by-side comparison on *Attention Is All You Need* (original English PDF vs. **Paper Translator Workflow** Arabic PDF vs. single-prompt **ChatGPT** Arabic PDF).

---

## Key Capabilities

- **Two-Stage Human-in-the-Loop (HITL) Workflow** via LangGraph `interrupt()` / `Command(resume=...)`:
  1. **Prerequisite Check:** Extracts domain prerequisites from the paper; the user marks which concepts they already know, which they want explained, and can add custom unfamiliar terms.
  2. **Translation Style Selection:** Generates 4 candidate translation styles on a representative paragraph so the user picks the tone/depth before full translation starts.
- **Zero-Drift Asset Preservation:** Figures, complex tables, and display/inline equations are bound to deterministic placeholders (`{{FIG_XXX}}`, `{{TABLE_XXX}}`, `{{MATH_XXX}}`) via a manifest dictionary—preventing LLM corruption, index shifts, or dropped visuals.
- **Consistent Terminology at Speed:** Builds a paper-wide **Frozen Glossary** first, then translates sections in parallel with bounded concurrency (`Semaphore`) while keeping technical terms consistent across the entire document.
- **Deterministic Prerequisite Callout Injection:** Unknown prerequisites are explained and injected programmatically once at their first relevant section (falling back to the first body section after the abstract—never the title/author header).
- **Offline, Hardened Arabic PDF Rendering:** Renders HTML → PDF in headless Playwright Chromium with locally vendored **KaTeX `0.16.11`** and **Noto Arabic** fonts, `nh3` HTML sanitization, strict `page.route` local-asset allowlisting (preventing XSS/SSRF/LFI), and `<bdi dir="ltr">` BiDi isolation for multi-word English phrases, cross-references, and URLs.
- **Production Operations & Observability:** Stateless API using S3 presigned URLs, atomic Celery task idempotency (`worker_tasks`), `tmpfs` ephemeral scratch storage + `try/finally` cleanup, structured JSON logs with `job_id` correlation, Nginx rate limiting, optional API-key auth, **LangSmith** end-to-end LLM/LangGraph tracing (with optional payload redaction), and Prometheus + Grafana metrics.

---

## Architecture

```mermaid
flowchart TD
    U[Client / UI] -->|1. POST /jobs/upload-url| API[Nginx + FastAPI]
    API -->|Presigned PUT URL| U
    U -->|2. PUT source.pdf| S3[(Supabase Storage S3)]
    U -->|3. POST /jobs/id/start| API
    API -->|Enqueue Task| R[(Redis)]
    R --> W[Celery Worker + LangGraph]

    W -->|POST /parse| D[Remote Docling GPU Service<br/>Beam / Production GPU<br/>or Colab Notebook for local testing]
    W <-->|Checkpoints & Metadata| DB[(Supabase Postgres)]
    W <-->|LLM Calls| LLM[OpenAI-Compatible / Ollama / Gemini]

    W -->|HITL #1 interrupt| DB
    U -.->|4. POST /resume/prerequisites| API
    W -->|HITL #2 interrupt| DB
    U -.->|5. POST /resume/style| API

    W -->|QA + nh3 + BiDi + Playwright/KaTeX| PDF[output.pdf]
    PDF -->|Upload| S3
    U -->|6. GET /jobs/id/download| API
    API -->|Presigned GET URL| U
```

---

## Remote Docling Architecture: Local Testing Notebook vs. Dedicated GPU Server (e.g., Beam)

### Local Testing with Colab (`running_LLM_from_OLLAMA_and_Docling.ipynb`)

The repository includes [`running_LLM_from_OLLAMA_and_Docling.ipynb`](./running_LLM_from_OLLAMA_and_Docling.ipynb) **strictly for local development and testing**. It lets you quickly spin up both:
- **Ollama** (e.g. `qwen4:35b-a3b` with Flash Attention and `262144` context window), and
- **Docling FastAPI `/parse`** (emitting structured reading-order `items`, bounding boxes, and `2.0x` high-DPI crops)

on a temporary Google Colab GPU exposed via Cloudflare Tunnels—so you can test the full pipeline end-to-end from your laptop without paying for always-on GPU infrastructure.

### Why Docling Should Run on a Separate Serverless/Remote GPU Server (Like [Beam](https://www.beam.cloud/)) in Production

In production, you should **not** bundle Docling inside the FastAPI or Celery Docker containers, nor rely on temporary Colab tunnels. Running Docling on a dedicated serverless GPU platform such as **Beam** (or Modal / RunPod / an isolated GPU microservice) is a deliberate architectural decision for five reasons:

1. **Lean, Fast CPU Containers for API & Workers:**
   Docling requires PyTorch, CUDA, and multiple heavy computer-vision models (Layout analysis, TableFormer, CodeFormula, OCR). Keeping Docling remote keeps the application Docker image small, fast to build, and deployable on inexpensive CPU-only nodes.
2. **Scale-to-Zero Cost Efficiency for Bursty Workloads:**
   PDF parsing is short and bursty—it executes **once per job** for a few seconds at the very start of the pipeline, while LLM translation and human wait times (HITL #1 and HITL #2) dominate total wall-clock duration. On a serverless GPU platform like **Beam**, Docling scales to zero when idle and bursts up on demand, avoiding 24/7 GPU VM costs.
3. **Independent Horizontal Scaling:**
   If 20 users upload 40-page papers simultaneously, Beam can autoscale GPU parser replicas independently of your Celery translation workers and FastAPI replicas.
4. **Memory & Crash Isolation:**
   Heavy PDF layout/OCR spikes or CUDA out-of-memory errors stay isolated inside the Docling service and cannot take down Celery workers, Redis consumers, or active LangGraph checkpoints.
5. **Drop-In Swap with Zero Code Changes:**
   `RemoteDoclingClient` (`src/utils/pdf_parser.py`) communicates over a single HTTP contract (`POST $DOCLING_PARSE_URL` returning structured `items` + base64 images). Moving from the local Colab test notebook to a production Beam endpoint only requires updating **`DOCLING_PARSE_URL`** in `.env`.

---

## Core Design Decisions

| Decision | Rationale |
| --- | --- |
| **Deterministic LangGraph Workflow (Not an Autonomous Agent)** | Document translation has a well-defined stage sequence (`parse → prerequisites → style → translate → render`). Code-orchestrated stages guarantee zero skipped sections, predictable latency/cost, and deterministic asset preservation instead of an unpredictable tool-calling loop. |
| **Presigned S3 URLs for Upload/Download** | Clients transfer `source.pdf` and `output.pdf` directly with Supabase Storage so FastAPI stays stateless and memory-light. |
| **Celery + Redis + Atomic Idempotency (`worker_tasks`)** | Long-running LLM/PDF stages stay off HTTP threads; atomic `idempotency_key` claims prevent duplicate execution on retries or double-clicks. |
| **LangGraph + `PostgresSaver` (`psycopg-pool`)** | HITL pauses survive worker restarts and scale across multiple worker replicas with pooled Postgres connections. |
| **Placeholder Manifest Binding (`{{FIG_XXX}}`, `{{TABLE_XXX}}`, `{{MATH_XXX}}`)** | Prevents LLMs from mangling HTML tables, math LaTeX, or image links; dictionary-key lookup eliminates index drift. |
| **Frozen Glossary + Parallel Section Translation** | Parallelizing sections cuts latency dramatically while a pre-built glossary enforces consistent Arabic terminology paper-wide. |
| **Programmatic Prerequisite Injection (`enrichment.py`)** | Injects each unknown prerequisite callout deterministically **once** using English/acronym/Arabic-glossary alias matching with a safe body-section fallback. |
| **Playwright Chromium + Vendored KaTeX + `nh3` + BiDi** | Produces crisp Arabic RTL typography and offline math rendering while blocking XSS, SSRF, and LFI via HTML sanitization and `page.route` allowlisting. |
| **Protocol-Based Dependency Injection (`typing.Protocol`)** | Decouples business logic from boto3, Supabase, and LLM SDKs so the full 102-test suite (including golden tests) runs locally in seconds. |
| **Ephemeral Scratch Cleanup (`try/finally` + `tmpfs`)** | Every parse/render uses an isolated `tmp/<job_id>/` directory deleted in `finally`, mounted on RAM `tmpfs` in Docker to prevent disk growth. |
| **LangSmith Tracing + Payload Redaction (`helpers/tracing.py`)** | Traces every LangGraph node and wrapped Gemini/OpenAI call (`@traceable`) for latency, token usage, and prompt debugging, with `LANGSMITH_HIDE_INPUTS` / `LANGSMITH_HIDE_OUTPUTS` flags to avoid sending sensitive paper text in production. |

---

## Project Structure

```text
├── src/
│   ├── main.py                        # FastAPI app factory, lifespan, logging & API-key middlewares
│   ├── celery_app.py                  # Celery app configuration (Redis broker/backend, acks_late)
│   ├── routes/                        # HTTP endpoints (/health, /ready, /jobs/*) & Pydantic schemes
│   ├── tasks/                         # Celery task definitions (start, resume prereqs, resume style)
│   ├── graph/                         # LangGraph state, builder, progress constants, and 5 pipeline nodes
│   ├── services/                      # Graph-to-DB state synchronization (job_sync.py)
│   ├── controllers/                   # TranslatorLLM domain orchestrator (chunking, glossary, translation)
│   ├── stores/
│   │   ├── llm/                       # LLMProvider interface, factory, Gemini/OpenAI providers, prompt templates
│   │   └── storage/                   # StorageProtocol & S3StorageProvider (Supabase S3)
│   ├── models/                        # JobModel, SupabaseJobModel, WorkerTaskModel, enums, Alembic migrations
│   ├── utils/                         # pdf_parser, pdf_renderer, placeholders, enrichment, parallel, qa_validator, metrics
│   ├── helpers/                       # config, runtime DI, protocols, retry, async_utils, logging, tracing
│   └── assets/                        # Locally vendored KaTeX 0.16.11 (CSS/JS/fonts) & Noto Arabic fonts
├── docker/                            # Dockerfile, docker-compose.yml, Nginx, Prometheus, Grafana
├── sql/                               # Supabase schema (phase3_supabase.sql) & checkpoint cleanup SQL
├── example/                           # Side-by-side PDF outputs (Original vs. Paper Translator Workflow vs. ChatGPT)
├── tests/                             # 102 unit, API, security, Playwright rendering, and golden tests
├── running_LLM_from_OLLAMA_and_Docling (1).ipynb  # Local dev/testing Colab notebook (Ollama + Docling)
├── .env.example                       # Environment configuration template
└── README.md                          # Project documentation & setup guide
```

---

## Quick Start

### 1. Database & Storage Setup (Supabase)

1. Create a Supabase project and an S3 storage bucket (default: `translator`).
2. Run [`sql/phase3_supabase.sql`](./sql/phase3_supabase.sql) in the Supabase SQL Editor to create `jobs`, `job_assets`, `hitl_decisions`, `glossary_entries`, and `worker_tasks`.
3. *(Recommended for production)* Run [`sql/checkpoint_cleanup.sql`](./sql/checkpoint_cleanup.sql) to install the `public.cleanup_completed_checkpoints(retention)` maintenance function:
   - **Why:** LangGraph's `PostgresSaver` stores full paper state snapshots in `checkpoints`, `checkpoint_blobs`, and `checkpoint_writes` and does not auto-prune them after a job finishes.
   - **How it works:** Safely deletes checkpoint rows only for terminal (`completed` or `failed`) jobs older than the retention window (default `7 days`) without touching active jobs, pending HITL threads, or `jobs` metadata.
   - **Run manually or schedule via Supabase `pg_cron`:**
     ```sql
     select public.cleanup_completed_checkpoints(interval '7 days');
     ```

### 2. Configure Environment

```bash
cp .env.example .env
```

Fill in the required values in `.env`:
- **Supabase:** `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `DATABASE_URL`, `SUPABASE_STORAGE_ENDPOINT`, `SUPABASE_STORAGE_REGION`, `SUPABASE_S3_ACCESS_KEY_ID`, `SUPABASE_S3_SECRET_ACCESS_KEY`.
- **LLM:** Set `LLM_PROVIDER=openai` (with `OPENAI_BASE_URL` & `OPENAI_MODEL`, e.g., Ollama/vLLM/OpenAI) or `LLM_PROVIDER=gemini` (with `GEMINI_API_KEY`).
- **Docling Parser:** Set `DOCLING_PARSE_URL` to your **Beam / remote GPU Docling endpoint** in production, or to the Cloudflare Tunnel URL from `running_LLM_from_OLLAMA_and_Docling.ipynb` for local testing.
- **LangSmith Tracing (Optional):** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` to trace all LangGraph nodes and LLM calls; set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` to redact paper contents from traces.

### 3. Run the Full Stack with Docker Compose

```bash
docker compose --env-file .env -f docker/docker-compose.yml up -d --build
```

Services started:
- **API & Swagger UI (via Nginx):** `http://127.0.0.1:8080/docs`
- **Health & Readiness:** `http://127.0.0.1:8080/health` and `http://127.0.0.1:8080/ready`
- **Prometheus:** `http://127.0.0.1:9090`
- **Grafana:** `http://127.0.0.1:3001`

To stop all services:

```bash
docker compose --env-file .env -f docker/docker-compose.yml down
```

---

## End-to-End API Flow

| Step | Method & Endpoint | Purpose |
| --- | --- | --- |
| 1 | `POST /jobs/upload-url` | Create a job and receive `job_id` + presigned S3 `upload_url`. |
| 2 | `PUT <upload_url>` | Upload `source.pdf` directly to S3 (`Content-Type: application/pdf`). |
| 3 | `POST /jobs/{job_id}/start` | Validate uploaded PDF and enqueue Stage 1 (parse + prerequisite extraction). |
| 4 | `GET /jobs/{job_id}/state` | Poll until `awaiting_prerequisites`; inspect extracted prerequisites (**HITL #1**). |
| 5 | `POST /jobs/{job_id}/resume/prerequisites` | Submit `known_ids`, `unknown_ids`, and optional `custom_unknown_terms`. |
| 6 | `GET /jobs/{job_id}/state` | Poll until `awaiting_style`; inspect the 4 generated style variants (**HITL #2**). |
| 7 | `POST /jobs/{job_id}/resume/style` | Submit chosen `style_id` to trigger glossary building, translation, enrichment, and PDF rendering. |
| 8 | `GET /jobs/{job_id}/download` | Once `completed`, retrieve a presigned download URL for `output.pdf`. |

> Optional authentication: set `API_KEYS=key1,key2` in `.env` to require `X-API-Key` on all `/jobs/*` endpoints (disabled by default when empty).

---

## Running Tests

```bash
pytest -q
```

The test suite covers API contracts, LangGraph HITL pause/resume transitions, Celery task idempotency, security boundaries (`nh3`, `page.route`, S3 path validation), Playwright Chromium + KaTeX rendering, and golden characterization snapshots.
