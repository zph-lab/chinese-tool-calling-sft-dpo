from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from toolft.metrics import read_jsonl, write_jsonl
from toolft.model_io import build_prompt
from toolft.schema import extract_tool_calls, normalize_tools


def _different_tool_name(tools: list[dict[str, Any]], current_name: str) -> str:
    for tool in tools:
        name = str(tool.get("name") or "")
        if name and name != current_name:
            return name
    return "unknown_tool"


def _corrupt_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    if not arguments:
        return {"missing_required_argument": ""}
    corrupted = dict(arguments)
    key = sorted(corrupted)[0]
    value = corrupted[key]
    if isinstance(value, bool):
        corrupted[key] = not value
    elif isinstance(value, int):
        corrupted[key] = value + 1
    elif isinstance(value, float):
        corrupted[key] = value + 1.0
    else:
        corrupted[key] = f"{value}_wrong"
    return corrupted


def make_rejected_variants(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls = extract_tool_calls(row)
    tools = normalize_tools(row.get("tools") or [])
    if calls:
        first = calls[0]
        first_name = str(first.get("name") or "")
        first_args = dict(first.get("arguments") or {})
        variants = [
            {"tool_calls": [{"name": first_name, "arguments": {}}]},
            {"tool_calls": [{"name": _different_tool_name(tools, first_name), "arguments": first_args}]},
            {"tool_calls": [{"name": first_name, "arguments": _corrupt_arguments(first_args)}]},
        ]
        if len(calls) > 1:
            variants.append({"tool_calls": calls[:-1]})
        else:
            variants.append({"tool_calls": []})
        return variants
    if tools:
        return [
            {"tool_calls": [{"name": tools[0]["name"], "arguments": {}}]},
            {"tool_calls": [{"name": "unknown_tool", "arguments": {}}]},
        ]
    return [{"tool_calls": [{"name": "unknown_tool", "arguments": {}}]}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()

    pairs = []
    for row in read_jsonl(args.input):
        prompt = build_prompt(row["messages"], normalize_tools(row.get("tools", [])))
        for idx, rejected in enumerate(make_rejected_variants(row)):
            pairs.append(
                {
                    "id": f"{row['id']}-neg{idx}",
                    "prompt": prompt,
                    "chosen": row["answer"],
                    "rejected": rejected,
                }
            )
            if args.max_pairs and len(pairs) >= args.max_pairs:
                write_jsonl(args.output, pairs)
                print({"pairs": len(pairs), "output": args.output})
                return
    write_jsonl(args.output, pairs)
    print({"pairs": len(pairs), "output": args.output})


if __name__ == "__main__":
    main()
