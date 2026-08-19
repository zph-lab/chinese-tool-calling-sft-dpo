from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from toolft.metrics import read_jsonl, write_jsonl
from toolft.model_io import build_prompt, parse_json_response


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, device_map="auto")

    rows = []
    for row in read_jsonl(args.input):
        if args.max_samples and len(rows) >= args.max_samples:
            break
        prompt = build_prompt(row["messages"], row.get("tools", []))
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        rows.append({"id": row["id"], **parse_json_response(text)})
    write_jsonl(args.output, rows)
    print({"predictions": len(rows), "output": args.output})


if __name__ == "__main__":
    main()
