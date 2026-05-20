"""
ADEPT Trainer — HTTP server.

Exposes two endpoints:
  POST /run-workflow/{template_id}  — ADEPT calls this when a template hits the threshold
  GET  /status/{template_id}        — check whether a training job is running/done
"""
from celery.result import AsyncResult
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.celery_app import celery_app
from src.tasks.training_task import training_task

app = FastAPI(title="ADEPT Trainer", version="0.1.0")


@app.post("/run-workflow/{template_id}", status_code=202)
def run_workflow(template_id: str):
    """
    Enqueue a training job for the given template.

    Uses template_id as the Celery task_id so the broker holds at most one pending
    entry per template. Returns 202 whether the job was freshly queued or already running —
    the deduplication lock inside the task handles the concurrent-execution case.
    """
    training_task.apply_async(args=[template_id], task_id=template_id)
    return {"status": "queued", "template_id": template_id}


@app.get("/status/{template_id}")
def get_status(template_id: str):
    """Return the current Celery task state for a template's training job."""
    result = AsyncResult(template_id, app=celery_app)
    response: dict = {"template_id": template_id, "state": result.state}

    if result.state == "FAILURE":
        response["error"] = str(result.info)
    elif result.state == "SUCCESS":
        response["result"] = result.result

    return JSONResponse(content=response)


@app.get("/health")
def health():
    return {"status": "ok"}
