import json

from scripts.train_sft import format_sft_batch, format_sft_example, tokenizer_trainer_kwargs
from toolft.progress import TrainingProgressCallback


def _row():
    return {
        "messages": [{"role": "user", "content": "book a flight"}],
        "tools": [{"name": "search_flights"}],
        "answer": {"tool_calls": [{"name": "search_flights", "arguments": {"to": "北京"}}]},
    }


def test_format_sft_example_appends_json_answer():
    formatted = format_sft_example(_row())

    assert formatted.endswith(json.dumps(_row()["answer"], ensure_ascii=False))
    assert "<|im_start|>assistant" in formatted


def test_format_sft_batch_returns_list_for_trl():
    formatted = format_sft_batch(_row())

    assert isinstance(formatted, list)
    assert len(formatted) == 1
    assert isinstance(formatted[0], str)


def test_tokenizer_kwargs_prefer_processing_class():
    class Trainer:
        def __init__(self, tokenizer=None, processing_class=None):
            pass

    assert tokenizer_trainer_kwargs(Trainer, "tok") == {"processing_class": "tok"}


def test_tokenizer_kwargs_support_legacy_tokenizer():
    class Trainer:
        def __init__(self, tokenizer=None):
            pass

    assert tokenizer_trainer_kwargs(Trainer, "tok") == {"tokenizer": "tok"}


def test_tokenizer_kwargs_skip_unknown_api():
    class Trainer:
        def __init__(self, model=None):
            pass

    assert tokenizer_trainer_kwargs(Trainer, "tok") == {}


def test_training_progress_callback_label():
    cb = TrainingProgressCallback("sft", heartbeat_seconds=1)

    assert cb.label == "sft"
