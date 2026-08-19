from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import extract_tool_calls, validate_tool_calls


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _argument_scores(pred_args: dict[str, Any], ref_args: dict[str, Any]) -> tuple[float, float]:
    if not ref_args and not pred_args:
        return 1.0, 1.0
    ref_items = Counter((str(k), str(v)) for k, v in ref_args.items())
    pred_items = Counter((str(k), str(v)) for k, v in pred_args.items())
    overlap = sum((ref_items & pred_items).values())
    precision = overlap / max(sum(pred_items.values()), 1)
    recall = overlap / max(sum(ref_items.values()), 1)
    if precision + recall == 0:
        return 0.0, 0.0
    return 2 * precision * recall / (precision + recall), float(pred_items == ref_items)


def score_examples(predictions: list[dict[str, Any]], references: list[dict[str, Any]]) -> dict[str, float]:
    by_id = {row["id"]: row for row in predictions}
    totals = Counter()
    sums = Counter()

    for ref in references:
        pred = by_id.get(ref["id"], {"id": ref["id"], "tool_calls": []})
        pred_calls = extract_tool_calls(pred)
        ref_calls = extract_tool_calls(ref)

        totals["examples"] += 1
        errors = validate_tool_calls(ref, pred_calls)
        sums["json_valid"] += float("parse_error" not in pred)
        sums["executable_success"] += float(not errors)
        sums["tool_count_match"] += float(len(pred_calls) == len(ref_calls))

        if not pred_calls and not ref_calls:
            sums["tool_name_exact"] += 1
            sums["arguments_em"] += 1
            sums["arguments_f1"] += 1
            sums["full_match"] += 1
            continue

        name_matches = 0
        arg_em = 0.0
        arg_f1 = 0.0
        for pred_call, ref_call in zip(pred_calls, ref_calls):
            name_matches += int(pred_call.get("name") == ref_call.get("name"))
            f1, em = _argument_scores(pred_call.get("arguments") or {}, ref_call.get("arguments") or {})
            arg_f1 += f1
            arg_em += em

        denom = max(len(ref_calls), 1)
        sums["tool_name_exact"] += name_matches / denom
        sums["arguments_f1"] += arg_f1 / denom
        sums["arguments_em"] += arg_em / denom
        sums["full_match"] += float(pred_calls == ref_calls)

    total = max(totals["examples"], 1)
    return {key: round(value / total, 4) for key, value in sums.items()} | {"num_examples": float(total)}
