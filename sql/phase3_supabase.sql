-- Phase 3: Supabase Postgres schema linked to the Storage bucket.
-- Safe to run after sql/phase2_worker_jobs.sql.
-- Run this in the Supabase SQL editor before starting the API/worker.

create table if not exists public.jobs (
  job_id text primary key,
  status text not null,
  stage text not null,
  progress double precision not null default 0,
  storage_bucket text not null default '',
  source_key text not null,
  source_md_key text,
  translated_md_key text,
  output_key text,
  error text,
  hitl jsonb,
  cache jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.jobs add column if not exists storage_bucket text not null default '';
alter table public.jobs add column if not exists source_md_key text;
alter table public.jobs add column if not exists translated_md_key text;

create table if not exists public.job_assets (
  id uuid primary key default gen_random_uuid(),
  job_id text not null references public.jobs(job_id) on delete cascade,
  storage_bucket text not null,
  object_key text not null,
  asset_kind text not null,
  content_type text,
  created_at timestamptz not null default now(),
  unique (storage_bucket, object_key)
);

create table if not exists public.hitl_decisions (
  id uuid primary key default gen_random_uuid(),
  job_id text not null references public.jobs(job_id) on delete cascade,
  decision_type text not null,
  payload jsonb not null,
  created_at timestamptz not null default now()
);

create table if not exists public.glossary_entries (
  id uuid primary key default gen_random_uuid(),
  job_id text not null references public.jobs(job_id) on delete cascade,
  source_term text not null,
  target_term text not null,
  created_at timestamptz not null default now(),
  unique (job_id, source_term)
);

create table if not exists public.glossary_audit_logs (
  id uuid primary key default gen_random_uuid(),
  job_id text not null references public.jobs(job_id) on delete cascade,
  glossary jsonb not null,
  created_at timestamptz not null default now()
);

create table if not exists public.worker_tasks (
  id uuid primary key default gen_random_uuid(),
  job_id text not null references public.jobs(job_id) on delete cascade,
  task_name text not null,
  idempotency_key text not null unique,
  status text not null,
  celery_task_id text,
  attempts integer not null default 0,
  error text,
  result jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz
);

create index if not exists job_assets_job_id_idx on public.job_assets(job_id);
create index if not exists job_assets_bucket_key_idx on public.job_assets(storage_bucket, object_key);
create index if not exists hitl_decisions_job_id_idx on public.hitl_decisions(job_id);
create index if not exists glossary_entries_job_id_idx on public.glossary_entries(job_id);
create index if not exists glossary_audit_logs_job_id_idx on public.glossary_audit_logs(job_id);
create index if not exists worker_tasks_job_id_idx on public.worker_tasks(job_id);

alter table public.jobs enable row level security;
alter table public.job_assets enable row level security;
alter table public.hitl_decisions enable row level security;
alter table public.glossary_entries enable row level security;
alter table public.glossary_audit_logs enable row level security;
alter table public.worker_tasks enable row level security;
