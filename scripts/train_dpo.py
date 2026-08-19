from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))


def tokenizer_trainer_kwargs(trainer_cls, tokenizer) -> dict:
    trainer_params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in trainer_params:
        return {"processing_class": tokenizer}
    if "tokenizer" in trainer_params:
        return {"tokenizer": tokenizer}
    return {}


def _compute_dtype(name: str):
    import torch

    return {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(str(name).lower(), torch.float16)


def _filter_kwargs(cls, kwargs: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def build_dpo_training_args(cfg: dict, pad_token_id: int | None = None):
    from transformers import TrainingArguments

    padding_value = 0 if pad_token_id is None else int(pad_token_id)
    base_kwargs = {
        "output_dir": cfg["output_dir"],
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": cfg.get(
            "per_device_eval_batch_size",
            cfg["per_device_train_batch_size"],
        ),
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "learning_rate": cfg["learning_rate"],
        "num_train_epochs": cfg["num_train_epochs"],
        "logging_steps": cfg["logging_steps"],
        "save_steps": cfg["save_steps"],
        "eval_steps": cfg["eval_steps"],
        "eval_strategy": "steps",
        "fp16": bool(cfg.get("fp16", True)),
        "bf16": bool(cfg.get("bf16", False)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", False)),
        "report_to": "none",
    }
    try:
        from trl import DPOConfig
    except ImportError:
        return TrainingArguments(**_filter_kwargs(TrainingArguments, base_kwargs)), False

    dpo_kwargs = {
        **base_kwargs,
        "beta": cfg["beta"],
        "label_pad_token_id": -100,
        "padding_value": padding_value,
        "max_length": cfg["max_length"],
        "max_prompt_length": cfg["max_prompt_length"],
        "model_init_kwargs": None,
        "ref_model_init_kwargs": None,
    }
    return DPOConfig(**_filter_kwargs(DPOConfig, dpo_kwargs)), True


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOTrainer

    from toolft.progress import TrainingProgressCallback

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id or tokenizer.pad_token_id

    quant_cfg = None
    if cfg.get("load_in_4bit"):
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_compute_dtype(cfg.get("bnb_4bit_compute_dtype", "float16")),
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name_or_path"],
        trust_remote_code=True,
        device_map="auto",
        quantization_config=quant_cfg,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.bos_token_id = tokenizer.bos_token_id
    peft_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        task_type="CAUSAL_LM",
    )

    def normalize(row):
        row["chosen"] = json.dumps(row["chosen"], ensure_ascii=False)
        row["rejected"] = json.dumps(row["rejected"], ensure_ascii=False)
        return row

    train = load_dataset("json", data_files=cfg["train_file"], split="train").map(normalize)
    eval_ds = load_dataset("json", data_files=cfg["eval_file"], split="train").map(normalize)
    training_args, uses_dpo_config = build_dpo_training_args(cfg, tokenizer.pad_token_id)
    trainer_kwargs = {
        "model": model,
        "ref_model": None,
        "args": training_args,
        "train_dataset": train,
        "eval_dataset": eval_ds,
        "peft_config": peft_cfg,
    }
    if not uses_dpo_config:
        trainer_kwargs.update(
            {
                "beta": cfg["beta"],
                "label_pad_token_id": -100,
                "padding_value": tokenizer.pad_token_id,
                "max_length": cfg["max_length"],
                "max_prompt_length": cfg["max_prompt_length"],
            }
        )
    trainer_kwargs.update(tokenizer_trainer_kwargs(DPOTrainer, tokenizer))
    trainer = DPOTrainer(**trainer_kwargs)
    trainer.add_callback(TrainingProgressCallback("dpo", heartbeat_seconds=300))
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
