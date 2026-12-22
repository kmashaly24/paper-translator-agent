from celery import Celery

from helpers.config import get_settings

settings = get_settings()

celery_app = Celery(
    "paper_translator",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["tasks.pipeline"],
)

celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_acks_on_failure_or_timeout=False,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=True,
    broker_connection_retry_on_startup=True,
    task_default_retry_delay=10,
    task_annotations={
        "*": {
            "acks_late": True,
            "reject_on_worker_lost": True,
        }
    },
)
