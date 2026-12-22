from helpers.config import Settings
from models.JobModel import JobStore
from models.SupabaseJobModel import SupabaseJobStore


def build_job_store(settings: Settings):
    backend = (settings.job_store_backend or "supabase").strip().lower()
    if backend == "supabase":
        return SupabaseJobStore(settings)
    if backend == "memory":
        return JobStore()
    raise ValueError(f"Unsupported job store backend: {backend}")
