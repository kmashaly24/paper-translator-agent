-- SC-06: Prune LangGraph checkpoint tables for terminal (completed/failed) jobs
-- older than the retention window without touching active HITL threads.
-- Safe to run periodically via pg_cron or scheduled maintenance.

create or replace function public.cleanup_completed_checkpoints(
  retention interval default interval '7 days'
)
returns bigint
language plpgsql
as $$
declare
  removed_count bigint := 0;
begin
  with expired_jobs as (
    select job_id
    from public.jobs
    where status in ('completed', 'failed')
      and updated_at < now() - retention
  ),
  del_writes as (
    delete from public.checkpoint_writes cw
    using expired_jobs ej
    where cw.thread_id = ej.job_id
  ),
  del_blobs as (
    delete from public.checkpoint_blobs cb
    using expired_jobs ej
    where cb.thread_id = ej.job_id
  ),
  del_checkpoints as (
    delete from public.checkpoints cp
    using expired_jobs ej
    where cp.thread_id = ej.job_id
    returning 1
  )
  select count(*) into removed_count from del_checkpoints;

  return removed_count;
end;
$$;
