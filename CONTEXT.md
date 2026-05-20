# ADEPT Trainer — Design Context

This document captures the design decisions, architecture rationale, and critique Q&A from the
session in which ADEPT and this trainer were built. Useful for anyone picking this up fresh.

---

## What ADEPT is

**ADEPT (Adaptive Deployment via Prompt Templates)** is a routing strategy for LiteLLM that
learns to route traffic to task-specific SLMs by observing prompt structure.

**Primary use case:** An agent or tool makes single-turn LLM calls with a fixed system prompt
(the task definition) and XML-tagged variable user content (the runtime input). ADEPT extracts
the structural skeleton, hashes it together with the system prompt, and uses that hash as a
routing key. Once a task-specific SLM is trained and deployed, all calls from that tool are
routed to it automatically.

**Why XML tags?**
Tags give developers explicit control over which parts of the prompt are variable. Without tags,
ADEPT falls back to automatic masking of IDs, emails, URLs, numbers, and UUIDs. Tags give 100%
hit rate for any well-behaved agent tool — the skeleton is always identical.

**Why SHA-256 hashing instead of vector similarity?**
Vector routing requires a vector DB, an embedding model, and a similarity threshold that someone
has to tune. ADEPT is deterministic: same structural skeleton + same system prompt = same hash =
same route, always. No infrastructure, no tuning, no false positives.

---

## The data flywheel

This is the core differentiation from other routers (complexity, tag, semantic):

1. Traffic starts routing to the default model (e.g. GPT-4o). Every response is stored.
2. When `conversations_threshold` is hit, the trainer is called.
3. Trainer fine-tunes a LoRA adapter on the accumulated data.
4. Adapter loads into vLLM. Model registers in LiteLLM. `target_model` updated in Postgres.
5. Future traffic from that tool routes to the cheap SLM — no restart, no config change.
6. At 2× threshold, 3× threshold... trainer re-runs, improving the SLM over time.

Other LiteLLM routers route between *existing* models. ADEPT routes to models that *don't exist
yet* — it builds the training data to create them.

---

## Architecture decisions

### System prompt included in the hash
The user message skeleton alone is not enough for routing isolation. Two different tools with
the same XML tag structure (e.g. `<doc></doc>`) would hash to the same template and share
training data. The system prompt is the identity of a tool — it is normalized and prepended
to the skeleton before hashing:

```
hash = SHA-256(normalized(system_prompt) + " | " + masked_user_skeleton)
```

This gives per-tool isolation: same tool → same hash, different tool → different hash.

### Single-turn only
Target SLMs are task-specific fine-tunes (invoice extraction, ticket classification, etc.).
These don't need tool-calling capabilities. Multi-turn agentic routing is explicitly out of
scope — the routing anchor for multi-turn conversations (which turn to hash?) is a harder
problem that would require a different design.

### Postgres as the shared contract
The trainer needs to read training data and write `target_model` back. This requires a shared
database. Rather than building a separate API layer, Postgres is used directly as the
integration contract:
- ADEPT writes conversations → trainer reads them
- Trainer writes `target_model` → ADEPT reads it

The DB is not an additional dependency — LiteLLM in production already runs with Postgres.

### vLLM dynamic LoRA loading
vLLM ≥ 0.4.x supports loading LoRA adapters without restarting via `POST /v1/load_lora_adapter`.
The base Gemma model stays resident in GPU memory. Each adapter is ~10–50MB. `--max-loras 20`
means you can serve 20 task-specific adapters simultaneously on a single GPU.

### Same-machine GPU sharing
vLLM runs with `--gpu-memory-utilization 0.70`, leaving ~30% for training. Training uses
batch_size=1 + gradient_checkpointing + 4-bit quantization to stay within that budget.
Minimum GPU: 24GB VRAM. PyTorch and vLLM allocators don't coordinate, so there is some
unpredictability — `--gpu-memory-utilization 0.65` is safer if OOM occurs.

### Celery + Redis for job execution
FastAPI `BackgroundTasks` was considered but rejected:
- No persistence across restarts
- No retry on failure
- No deduplication

Celery with Redis broker gives:
- Durable job queue (survives API restart)
- Automatic retry on exception (max 2 retries, 60s delay)
- `task_id=template_id` prevents duplicate queue entries
- Redis lock inside the task prevents concurrent training for the same template
- `GET /status/{template_id}` for observability

---

## Critique Q&A

**Q: Why not just use complexity routing?**
Complexity routing routes by prompt difficulty. ADEPT routes by task identity. A long invoice is
"complex" by complexity routing → GPT-4o. ADEPT sees it as "invoice extractor template" →
trained Gemma LoRA. For narrow repetitive tasks, the fine-tuned model is often *more accurate*
than GPT-4o, not just cheaper.

**Q: Why not hardcode routing after training?**
With ADEPT, writing `target_model` in Postgres IS the routing config. No deployment, no restart,
no config file change. The trainer writes one SQL row; ADEPT picks it up on the next request.

**Q: What if the trained SLM produces worse outputs?**
The trainer controls `target_model`. If quality is poor, don't write the field (or revert it).
ADEPT follows whatever `target_model` says — quality gating is the trainer's responsibility.

**Q: What if the system prompt changes?**
Hash changes → template miss → fallback to default model. The new prompt starts collecting its
own training data from scratch. You can mitigate with `seed_config` to pre-register the new
template with the correct `target_model` while data accumulates.

**Q: 1000 conversations before training — no savings on day 1.**
Correct. ADEPT is a long-game investment. The threshold is configurable; for high-traffic tools
set it lower. Fine-tuning cost (~$100–500) is recovered within a day of post-training traffic
at 25× cost reduction (GPT-4o ~$0.005/call vs Gemma LoRA ~$0.0002/call).

**Q: Is this production-ready?**
The routing and data collection layer (in LiteLLM) is solid. This trainer is a *reference
implementation* — it shows the integration contract and a working pipeline. Production
hardening (eval before `target_model` update, model versioning, rollback, monitoring) is
the operator's responsibility.

---

## Known limitations / future work

- **No quality gate before routing.** The trainer updates `target_model` unconditionally after
  training. A production system should run evals on a held-out set and only update if quality
  meets a threshold.

- **No model versioning.** Each re-training run overwrites the adapter in `ADAPTER_DIR/{template_id}/`.
  A production system should version adapters (e.g. `{template_id}-v2/`) and keep rollback capability.

- **seeded templates lack system_prompt.** Templates added via `seed_config` don't have a system
  prompt stored in `additional_information`. The trainer falls back to an empty system turn.

- **vLLM `/v1/load_lora_adapter` is vLLM ≥ 0.4.x only.** Pin your vLLM version.

- **`--max-loras` cap.** If you train more adapters than `--max-loras`, vLLM will evict the
  least-recently-used adapter from memory. On the next request for an evicted adapter, vLLM
  reloads it from disk — a latency spike on that one request. Size `--max-loras` to your
  expected number of active templates.
