from celery import Celery
from celery.signals import setup_logging

from helpers.config import get_settings
from helpers.logging import configure_logging

settings = get_settings()


@setup_logging.connect
def _configure_celery_logging(**_kwargs) -> None:
    configure_logging(get_settings().log_level)


celery_app = Celery(
    "paper_translator",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["tasks.pipeline"],
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_acks_on_failure_or_timeout=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=True,
    task_ignore_result=not settings.celery_task_always_eager,
    result_expires=3600,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": settings.celery_visibility_timeout_seconds,
    },
    task_soft_time_limit=settings.celery_task_soft_time_limit_seconds,
    task_time_limit=settings.celery_task_time_limit_seconds,
    task_default_retry_delay=10,
    task_annotations={
        "*": {
            "acks_late": True,
            "reject_on_worker_lost": True,
        }
    },
)
