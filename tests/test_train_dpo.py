import pytest

from scripts.train_dpo import build_dpo_training_args, tokenizer_trainer_kwargs
from scripts.build_dpo_pairs import make_rejected_variants
from toolft.model_io import build_prompt
from toolft.progress import TrainingProgressCallback


def test_dpo_tokenizer_kwargs_prefer_processing_class():
    class Trainer:
        def __init__(self, tokenizer=None, processing_class=None):
            pass

    assert tokenizer_trainer_kwargs(Trainer, "tok") == {"processing_class": "tok"}


def test_build_dpo_training_args_sets_compatible_fields():
    pytest.importorskip("transformers")

    args, _ = build_dpo_training_args(
        {
            "output_dir": "outputs/test",
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 0.00005,
            "num_train_epochs": 1,
            "logging_steps": 1,
            "save_steps": 10,
            "eval_steps": 10,
            "fp16": False,
            "bf16": False,
            "beta": 0.05,
            "max_length": 1536,
            "max_prompt_length": 1152,
        },
        pad_token_id=151643,
    )

    assert args.output_dir == "outputs/test"
    assert args.per_device_eval_batch_size == 1


def test_build_prompt_uses_chat_template_prefix():
    prompt = build_prompt([{"role": "user", "content": "hello"}], [{"name": "tool"}])

    assert "<|im_start|>system" in prompt
    assert "<|im_start|>user" in prompt


def test_training_progress_callback_label():
    cb = TrainingProgressCallback("dpo", heartbeat_seconds=1)

    assert cb.label == "dpo"


def test_make_rejected_variants_include_hard_negatives():
    row = {
        "tools": [{"name": "search_flights"}, {"name": "book_hotel"}],
        "answer": {"tool_calls": [{"name": "search_flights", "arguments": {"to": "北京"}}]},
    }

    variants = make_rejected_variants(row)

    assert {"tool_calls": [{"name": "search_flights", "arguments": {}}]} in variants
    assert {"tool_calls": [{"name": "book_hotel", "arguments": {"to": "北京"}}]} in variants
    assert any(
        call["arguments"].get("to") == "北京_wrong"
        for variant in variants
        for call in variant["tool_calls"]
    )
