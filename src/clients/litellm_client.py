"""
LiteLLM proxy client for registering a newly trained model.

After registration, ADEPT can route requests to model_name and the proxy
will forward them to vLLM with the correct LoRA adapter name.
"""
import httpx

from src.config import settings


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.LITELLM_API_KEY}"}


def model_exists(model_name: str) -> bool:
    """Return True if a model with this name is already registered in the proxy."""
    resp = httpx.get(f"{settings.LITELLM_URL}/model/info", headers=_headers(), timeout=10)
    resp.raise_for_status()
    models = resp.json().get("data", [])
    return any(m.get("model_name") == model_name for m in models)


def register_model(model_name: str) -> None:
    """
    Register a trained LoRA adapter as a routable model in the LiteLLM proxy.

    model_name is used both as the LiteLLM model_name and as the vLLM lora_name —
    they must match so vLLM can resolve the adapter from the model field in the request.

    Idempotent: skips registration if the model already exists (handles re-training runs).
    """
    if model_exists(model_name):
        return

    resp = httpx.post(
        f"{settings.LITELLM_URL}/model/new",
        headers=_headers(),
        json={
            "model_name": model_name,
            "litellm_params": {
                # hosted_vllm/ prefix tells LiteLLM to route to the vLLM OpenAI-compatible API.
                # The model name after the prefix must match the lora_name loaded in vLLM.
                "model": f"hosted_vllm/{model_name}",
                # hosted_vllm provider expects the OpenAI-compatible /v1 prefix in api_base;
                # without it LiteLLM POSTs /chat/completions (no /v1) which vLLM 404s.
                "api_base": f"{settings.VLLM_URL}/v1",
                "api_key": "EMPTY",
            },
        },
        timeout=10,
    )
    resp.raise_for_status()
