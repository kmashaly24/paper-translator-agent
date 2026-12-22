from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "gemini"
    llm_max_input_tokens: int = 12000
    llm_max_retries: int = 4
    llm_max_concurrency: int | None = None
    llm_temperature: float = 0.1
    prerequisite_max_items: int = 12

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_quality_model: str = "gemini-3.8-flash"
    # Kept for .env compatibility (runtime uses llm_max_input_tokens).
    gemini_max_input_tokens: int = 12000
    gemini_max_retries: int = 4
    gemini_max_concurrency: int = 5
    storage_max_concurrency: int = 10

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_quality_model: str = "gpt-4o"
    openai_timeout_seconds: float = 180.0
    openai_disable_reasoning: bool = True

    supabase_url: str = ""
    database_url: str = ""
    supabase_db_sslmode: str = "require"
    supabase_service_role_key: str = ""
    supabase_storage_endpoint: str = ""
    supabase_storage_region: str = "us-east-1"
    supabase_s3_access_key_id: str = ""
    supabase_s3_secret_access_key: str = ""
    supabase_storage_bucket: str = "paper-translator"
    storage_presign_expires_seconds: int = 900
    storage_max_presign_seconds: int = 900
    storage_max_upload_bytes: int = 50 * 1024 * 1024

    target_language: str = "ar"
    app_name: str = "paper-translator-agent"
    temp_dir: str = Field(default="tmp")
    api_keys: str = ""
    log_level: str = "INFO"
    ready_cache_ttl_seconds: float = 5.0

    metrics_enabled: bool = True
    metrics_path: str = "/metrics"
    # Consumed by docker-compose.yml (declared here so .env stays validated).
    prometheus_port: int = 9090
    prometheus_scrape_interval: str = "15s"
    prometheus_scrape_target: str = "api:8000"
    grafana_port: int = 3001
    grafana_admin_user: str = "admin"
    grafana_admin_password: str = "admin"
    grafana_allow_sign_up: bool = False

    langsmith_tracing: bool = True
    langsmith_api_key: str = ""
    langsmith_project: str = "paper-translator-agent"
    langsmith_endpoint: str = "https://aws.api.smith.langchain.com"
    langsmith_hide_inputs: bool = False
    langsmith_hide_outputs: bool = False

    redis_url: str = "redis://127.0.0.1:6379/0"
    celery_broker_url: str = "redis://127.0.0.1:6379/0"
    celery_result_backend: str = "redis://127.0.0.1:6379/1"
    celery_task_always_eager: bool = False
    celery_visibility_timeout_seconds: int = 21600
    celery_task_soft_time_limit_seconds: int = 1800
    celery_task_time_limit_seconds: int = 2100
    worker_task_lease_seconds: int = 1800

    job_store_backend: str = "supabase"
    checkpointer_backend: str = "postgres"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    docling_parse_url: str = ""
    docling_parse_timeout_seconds: float = 300.0
    docling_do_ocr: bool = False
    docling_do_formula_enrichment: bool = True
    docling_do_table_structure: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
