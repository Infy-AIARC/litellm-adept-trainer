# ADEPT Trainer

Reference implementation of the trainer side of the [ADEPT routing strategy](https://github.com/BerriAI/litellm) for LiteLLM.

ADEPT collects conversations from your LLM traffic and routes structurally similar prompts to task-specific SLMs. This service closes the loop: when enough conversations accumulate for a template, ADEPT calls this trainer, which fine-tunes a LoRA adapter on Gemma and hot-loads it into vLLM — no restart required.

---

## How it fits together

```
Agent/Tool ──► LiteLLM Proxy (ADEPT router)
                    │  stores conversations in Postgres
                    │  triggers POST /run-workflow/{template_id}
                    ▼
              adept-trainer (this service)
                    │  fetches conversations from Postgres
                    │  trains LoRA on Gemma
                    │  POST vllm/v1/load_lora_adapter
                    │  POST litellm/model/new
                    │  UPDATE templates SET target_model = ...
                    ▼
              vLLM serving Gemma + LoRA adapters
```

---

## Requirements

**GPU:** Minimum **24GB VRAM** for same-machine setup (vLLM uses 70%, trainer uses the rest).

**Software:**
- Docker + Docker Compose
- vLLM ≥ 0.4.x running on the host (see below)

---

## Setup

### 1. Start vLLM on the host

vLLM must run directly on the host to access the GPU. The `--gpu-memory-utilization 0.70` flag leaves headroom for the training process.

```bash
pip install vllm
VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve google/gemma-4-E2B-it \
  --enable-lora \
  --max-loras 20 \
  --max-lora-rank 64 \
  --gpu-memory-utilization 0.70 \
  --port 8000
```

> **Required:** `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` enables the `POST /v1/load_lora_adapter`
> endpoint. Without it the endpoint is silently absent and the trainer will receive 404.

### 2. Configure the trainer

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Key variables:

| Variable | Description | Default |
|---|---|---|
| `DB_URL` | Postgres connection string (same DB as LiteLLM ADEPT router) | `postgresql://adept:adept@localhost:5432/adept` |
| `REDIS_URL` | Redis connection string | `redis://localhost:6379/0` |
| `VLLM_URL` | vLLM server URL | `http://localhost:8000` |
| `LITELLM_URL` | LiteLLM proxy URL | `http://localhost:4000` |
| `LITELLM_API_KEY` | LiteLLM admin API key | — |
| `ADAPTER_DIR` | Path where adapters are saved (must be readable by vLLM) | `/adapters` |
| `BASE_MODEL` | Base model name (must match what vLLM is serving) | `google/gemma-4-E2B-it` |
| `MIN_TRAINING_SAMPLES` | Minimum conversations before training starts | `50` |

### 3. Start the trainer

```bash
docker-compose up --build
```

This starts:
- **Redis** — Celery broker and result backend
- **Postgres** — training data storage (shared with LiteLLM)
- **trainer-api** — FastAPI webhook receiver on port 9000
- **trainer-worker** — Celery worker that runs the actual training job

### 4. Configure LiteLLM ADEPT router

In your LiteLLM model config, set `trainer_url` to point at this service:

```yaml
model_name: my-adept-router
litellm_params:
  model: adept/my-adept-router
  adept_router_default_model: gpt-4o
  adept_router_trainer_url: http://localhost:9000
  adept_router_conversations_threshold: 1000
  adept_router_pg_host: localhost
  adept_router_pg_database: adept
  adept_router_pg_user: adept
  adept_router_pg_password: adept
```

---

## Endpoints

### `POST /run-workflow/{template_id}`
Called by ADEPT when a template reaches the conversations threshold.

Returns `202 Accepted` immediately. The training job runs asynchronously via Celery.

```bash
curl -X POST http://localhost:9000/run-workflow/my-template-id
```

### `GET /status/{template_id}`
Check the state of a training job.

```bash
curl http://localhost:9000/status/my-template-id
# {"template_id": "...", "state": "SUCCESS", "result": {"status": "success", ...}}
```

States: `PENDING` | `STARTED` | `SUCCESS` | `FAILURE` | `RETRY`

### `GET /health`
Liveness check.

---

## What the training job does

1. **Fetch** — reads all conversations for the template from Postgres
2. **Format** — converts prompt/response pairs into Gemma instruction-tuning format using the stored system prompt
3. **Train** — fine-tunes a LoRA adapter (rank 16) using TRL's `SFTTrainer`
4. **Load** — calls `POST /v1/load_lora_adapter` on the running vLLM server
5. **Register** — adds the new model to the LiteLLM proxy via `POST /model/new`
6. **Update** — writes `target_model` back to Postgres; ADEPT routes future traffic to the SLM on the next request

---

## Job deduplication

If ADEPT triggers the webhook a second time while a job is already running (e.g. at the 2000-conversation threshold while the 1000-conversation job is still training), the second Celery task sees a Redis lock and exits cleanly. The first job completes normally.

---

## GPU memory

vLLM and the trainer share a single GPU using a time-based approach:

- vLLM runs with `--gpu-memory-utilization 0.70`, leaving ~30% VRAM free
- Training uses batch size 1 + gradient checkpointing + 4-bit quantization to fit within that budget
- On a 24GB GPU (A10G / RTX 3090): ~7GB available for training — sufficient for Gemma-4-E2B LoRA rank 16

If you see OOM errors, reduce `--gpu-memory-utilization` further or reduce `LORA_RANK` in `.env`.

---

## License

MIT — see [LICENSE](LICENSE).
