"""
vLLM client for dynamically loading a trained LoRA adapter into a running server.

Requires vLLM >= 0.4.x and VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 at vLLM startup.
Without that env var the /v1/load_lora_adapter endpoint is silently not registered
and all calls return 404.

The base model stays loaded in GPU memory; only the adapter weights are added.
After loading, any request with model=lora_name will be served using that adapter.
"""
import httpx

from src.config import settings


def unload_lora_adapter(lora_name: str) -> None:
    """Unload a LoRA adapter. Silently ignores 'not found' so callers can use this defensively."""
    resp = httpx.post(
        f"{settings.VLLM_URL}/v1/unload_lora_adapter",
        json={"lora_name": lora_name},
        timeout=10,
    )
    # 400/404 = adapter not currently loaded; that is fine for our unload-then-load pattern.
    if resp.status_code not in (200, 400, 404):
        resp.raise_for_status()


def load_lora_adapter(lora_name: str, lora_path: str) -> None:
    """
    Tell the running vLLM server to load a new LoRA adapter from the local filesystem.

    Idempotent: unloads any existing adapter with the same name first so re-training
    a template replaces the old weights instead of getting rejected with 400.
    """
    unload_lora_adapter(lora_name)
    resp = httpx.post(
        f"{settings.VLLM_URL}/v1/load_lora_adapter",
        json={"lora_name": lora_name, "lora_path": lora_path},
        timeout=30,
    )
    resp.raise_for_status()


def list_loaded_adapters() -> list:
    """Return the list of currently loaded models/adapters from vLLM."""
    resp = httpx.get(f"{settings.VLLM_URL}/v1/models", timeout=10)
    resp.raise_for_status()
    return resp.json().get("data", [])
