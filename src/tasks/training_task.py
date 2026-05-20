"""
Celery task wrapper around the training job.

Deduplication: a Redis lock keyed adept:lock:{template_id} prevents two workers from
training the same template concurrently. If ADEPT re-triggers the webhook mid-training
(e.g. threshold hit again at 2000 conversations), the second task sees the lock and exits
cleanly. The lock expires after 2 hours — enough for any reasonable training run.

Retry: on unexpected failure the task retries twice with a 60-second delay, so transient
errors (DB hiccup, vLLM not yet ready) resolve themselves.
"""
import logging

import redis as redis_lib

from src.celery_app import celery_app
from src.config import settings
from src.jobs.training_job import run_training_job

logger = logging.getLogger(__name__)

_redis = redis_lib.Redis.from_url(settings.REDIS_URL, decode_responses=True)

LOCK_TTL_SECONDS = 7200  # 2 hours


@celery_app.task(
    bind=True,
    autoretry_for=(Exception,),
    max_retries=2,
    default_retry_delay=60,
    name="adept_trainer.training_task",
)
def training_task(self, template_id: str) -> dict:
    lock = _redis.lock(f"adept:lock:{template_id}", timeout=LOCK_TTL_SECONDS)

    if not lock.acquire(blocking=False):
        logger.info(f"[{template_id}] Training already in progress, skipping duplicate run")
        return {"status": "skipped", "reason": "already_running", "template_id": template_id}

    try:
        run_training_job(template_id)
        return {"status": "success", "template_id": template_id}
    except Exception as exc:
        logger.exception(f"[{template_id}] Training failed: {exc}")
        raise  # re-raise so Celery autoretry kicks in
    finally:
        # Release lock on success or final failure.
        # On retry, the next attempt re-acquires it — this is intentional.
        try:
            lock.release()
        except redis_lib.exceptions.LockNotOwnedError:
            pass  # TTL expired during a very long run; harmless
