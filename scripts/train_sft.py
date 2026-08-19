from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))


def format_sft_example(row: dict) -> str:
    from toolft.model_io import build_prompt

    answer = json.dumps(row["answer"], ensure_ascii=False)
    return build_prompt(row["messages"], row["tools"]) + " " + answer


def format_sft_batch(row: dict) -> list[str]:
    return [format_sft_example(row)]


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


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    from toolft.progress import TrainingProgressCallback

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name_or_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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

    train = load_dataset("json", data_files=cfg["train_file"], split="train")
    eval_ds = load_dataset("json", data_files=cfg["eval_file"], split="train")
    peft_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        task_type="CAUSAL_LM",
    )
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get(
            "per_device_eval_batch_size",
            cfg["per_device_train_batch_size"],
        ),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_train_epochs"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        eval_steps=cfg["eval_steps"],
        eval_strategy="steps",
        fp16=bool(cfg.get("fp16", True)),
        bf16=bool(cfg.get("bf16", False)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        report_to="none",
    )
    trainer_kwargs = {
        "model": model,
        "train_dataset": train,
        "eval_dataset": eval_ds,
        "peft_config": peft_cfg,
        "formatting_func": format_sft_batch,
        "args": training_args,
        "max_seq_length": cfg["max_seq_length"],
    }
    trainer_kwargs.update(tokenizer_trainer_kwargs(SFTTrainer, tokenizer))
    trainer = SFTTrainer(
        **trainer_kwargs,
    )
    trainer.add_callback(TrainingProgressCallback("sft", heartbeat_seconds=300))
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
