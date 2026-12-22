-- Run this in the Supabase SQL editor before starting the API/worker.

create table if not exists public.jobs (
  job_id text primary key,
  status text not null,
  stage text not null,
  progress double precision not null default 0,
  source_key text not null,
  output_key text,
  error text,
  hitl jsonb,
  cache jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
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

create index if not exists worker_tasks_job_id_idx on public.worker_tasks(job_id);

alter table public.jobs enable row level security;
alter table public.worker_tasks enable row level security;
