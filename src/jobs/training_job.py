"""
Core training pipeline: fetch → format → train LoRA → load into vLLM → register → update DB.

Called by the Celery task. All steps are synchronous and sequential — GPU training is
inherently single-threaded on the same device, so there is no benefit to parallelism here.
"""
import logging
import os
from typing import Any, Dict, List

from src.clients import db, litellm_client, vllm_client
from src.config import settings

logger = logging.getLogger(__name__)


def run_training_job(template_id: str) -> None:
    logger.info(f"[{template_id}] Starting training job")

    conversations = db.fetch_conversations(template_id)
    if len(conversations) < settings.MIN_TRAINING_SAMPLES:
        raise ValueError(
            f"[{template_id}] Only {len(conversations)} conversations available; "
            f"need at least {settings.MIN_TRAINING_SAMPLES}. Aborting."
        )

    template_meta = db.fetch_template(template_id)
    # System prompt defines the task. ADEPT stores it in additional_information when a template
    # is first created from a real request. Seeded templates may not have it — use empty string.
    system_prompt: str = (
        (template_meta or {}).get("additional_information") or {}
    ).get("system_prompt", "")

    dataset = _format_dataset(conversations, system_prompt)
    logger.info(f"[{template_id}] Formatted {len(dataset)} training samples")

    adapter_path = _train_lora(template_id, dataset)
    logger.info(f"[{template_id}] LoRA adapter saved to {adapter_path}")

    vllm_client.load_lora_adapter(lora_name=template_id, lora_path=adapter_path)
    logger.info(f"[{template_id}] Adapter loaded into vLLM")

    litellm_client.register_model(model_name=template_id)
    logger.info(f"[{template_id}] Model registered in LiteLLM")

    db.update_target_model(template_id, model_name=template_id)
    logger.info(f"[{template_id}] target_model updated in Postgres — routing is live")


def _format_dataset(
    conversations: List[Dict[str, Any]], system_prompt: str
) -> List[Dict[str, Any]]:
    """
    Convert raw prompt/response pairs into Gemma instruction-tuning format.

    Each sample is a list of chat turns. The tokenizer's apply_chat_template()
    will render these into the model's expected format during training.
    """
    samples = []
    for conv in conversations:
        turns = []
        if system_prompt:
            turns.append({"role": "system", "content": system_prompt})
        turns.append({"role": "user", "content": conv["prompt"]})
        turns.append({"role": "assistant", "content": conv["response"]})
        samples.append({"messages": turns})
    return samples


def _train_lora(template_id: str, dataset: List[Dict[str, Any]]) -> str:
    """
    Fine-tune a LoRA adapter on top of the base Gemma model.

    Memory strategy for same-machine setup:
    - vLLM is configured with --gpu-memory-utilization 0.70, leaving ~30% VRAM.
    - Training uses batch_size=1 + gradient_checkpointing to stay within that budget.
    - On a 24GB GPU (~7GB free): Gemma-2B LoRA rank 16 fits comfortably.
    """
    # Defer heavy imports — keeps the API server startup fast.
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    adapter_path = os.path.join(settings.ADAPTER_DIR, template_id)
    os.makedirs(adapter_path, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    # 4-bit quantization keeps the base model footprint small during training,
    # since vLLM already holds the fp16 weights in GPU memory for inference.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings.BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=settings.LORA_RANK,
        lora_alpha=settings.LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=settings.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Newer TRL (>=0.12) no longer auto-converts `messages` -> tokens; render each
    # sample to a single `text` string using the tokenizer's chat template up front.
    def _render(sample: Dict[str, Any]) -> Dict[str, str]:
        return {
            "text": tokenizer.apply_chat_template(
                sample["messages"], tokenize=False, add_generation_prompt=False
            )
        }

    hf_dataset = Dataset.from_list([_render(s) for s in dataset])

    sft_config = SFTConfig(
        output_dir=adapter_path,
        num_train_epochs=settings.TRAIN_EPOCHS,
        per_device_train_batch_size=1,
        gradient_checkpointing=True,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="no",       # we save manually below
        report_to="none",         # no wandb/tensorboard in a sample trainer
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=hf_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()

    # Save only the LoRA adapter weights — not the full model.
    # vLLM loads these on top of its already-resident base model weights.
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    return adapter_path
