from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from toolft.metrics import read_jsonl, write_jsonl
from toolft.model_io import normalize_messages
from toolft.schema import extract_tool_calls, normalize_tools


def _load_sample() -> list[dict[str, Any]]:
    return read_jsonl(Path("data/sample/tool_calls.jsonl"))


def _load_hf_dataset(name: str, max_samples: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    dataset = load_dataset(name, split="train", token=token)
    rows = []
    for item in dataset:
        rows.append(convert_xlam_row(item))
        if max_samples and len(rows) >= max_samples:
            break
    return rows


def convert_xlam_row(item: dict[str, Any]) -> dict[str, Any]:
    query = item.get("query") or item.get("instruction") or item.get("messages") or ""
    messages = normalize_messages(query)

    tools = normalize_tools(item.get("tools") or item.get("functions") or item.get("tool") or [])

    answer = item.get("answer") or item.get("answers") or item.get("tool_calls") or item.get("output") or {}
    if isinstance(answer, list):
        answer = {"tool_calls": answer}
    elif isinstance(answer, str):
        try:
            parsed = json.loads(answer)
            answer = parsed if isinstance(parsed, dict) else {"tool_calls": parsed}
        except json.JSONDecodeError:
            answer = {"raw": answer, "tool_calls": []}
    final = answer.get("final") if isinstance(answer, dict) else None
    answer = {"tool_calls": extract_tool_calls({"answer": answer})}
    if final:
        answer["final"] = final

    return {
        "id": str(item.get("id") or item.get("idx") or abs(hash(str(item)))),
        "messages": messages,
        "tools": tools,
        "answer": answer,
    }


def augment_zh(row: dict[str, Any]) -> dict[str, Any]:
    cloned = {**row, "id": f"{row['id']}-zh-aug"}
    messages = []
    for msg in row["messages"]:
        content = msg["content"]
        if all(ord(ch) < 128 for ch in content):
            content = f"请用中文理解这个需求并完成工具调用：{content}"
        messages.append({"role": msg["role"], "content": content})
    cloned["messages"] = messages
    return cloned


def split_rows(rows: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    random.Random(seed).shuffle(rows)
    n = len(rows)
    train_end = max(1, int(n * 0.8))
    dev_end = max(train_end + 1, int(n * 0.9)) if n > 2 else train_end
    return rows[:train_end], rows[train_end:dev_end], rows[dev_end:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Salesforce/xlam-function-calling-60k")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-sample", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    rows = _load_sample() if args.use_sample else _load_hf_dataset(args.dataset, args.max_samples)
    if not args.no_augment:
        rows = rows + [augment_zh(row) for row in rows]
    train, dev, test = split_rows(rows, args.seed)

    out = Path(args.output_dir)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "dev.jsonl", dev)
    write_jsonl(out / "test.jsonl", test or dev)
    print({"train": len(train), "dev": len(dev), "test": len(test or dev)})


if __name__ == "__main__":
    main()
