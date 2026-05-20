from celery import Celery

from src.config import settings

celery_app = Celery(
    "adept_trainer",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=["src.tasks.training_task"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Keep task results for 24 hours — long enough to check status, short enough not to fill Redis.
    result_expires=86400,
    # One worker thread per process; training is GPU-bound, parallelism only causes contention.
    worker_concurrency=1,
    task_track_started=True,
)
