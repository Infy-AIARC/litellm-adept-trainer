from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Postgres — same DB that the ADEPT router writes to
    DB_URL: str = "postgresql://adept:adept@localhost:5432/adept"

    # Redis — Celery broker and result backend
    REDIS_URL: str = "redis://localhost:6379/0"

    # vLLM server running on the same machine
    VLLM_URL: str = "http://localhost:8000"

    # LiteLLM proxy
    LITELLM_URL: str = "http://localhost:4000"
    LITELLM_API_KEY: str = ""

    # Base model served by vLLM; LoRA adapters are trained on top of this
    BASE_MODEL: str = "google/gemma-4-E2B-it"

    # Filesystem path readable by both this process and the vLLM server.
    # On the same machine this is a local directory; in a multi-node setup use a shared volume.
    ADAPTER_DIR: str = "/adapters"

    # Minimum conversations required before training starts.
    # Below this the job aborts — not enough signal for a useful fine-tune.
    MIN_TRAINING_SAMPLES: int = 50

    # LoRA hyperparameters
    LORA_RANK: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    TRAIN_EPOCHS: int = 3


settings = Settings()
