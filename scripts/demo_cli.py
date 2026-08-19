from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from toolft.mock_tools import execute_tool_call
from toolft.model_io import parse_json_response


TOOLS = [
    {
        "name": "get_weather",
        "description": "查询城市天气预报。",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"}}, "required": ["city", "date"]},
    },
    {
        "name": "create_reminder",
        "description": "创建日程提醒。",
        "parameters": {"type": "object", "properties": {"time": {"type": "string"}, "content": {"type": "string"}}, "required": ["time", "content"]},
    },
]


def mock_predict(text: str) -> dict:
    if "天气" in text:
        city = "上海" if "上海" in text else "北京"
        date = "明天" if "明天" in text else "今天"
        return {"tool_calls": [{"name": "get_weather", "arguments": {"city": city, "date": date}}]}
    if "提醒" in text:
        return {"tool_calls": [{"name": "create_reminder", "arguments": {"time": "待确认", "content": text}}]}
    return {"tool_calls": [], "final": "这个问题不需要调用工具。"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model")
    args = parser.parse_args()

    model = tokenizer = None
    if not args.mock:
        if not args.model:
            raise SystemExit("Use --mock or provide --model.")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from toolft.model_io import build_prompt

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, device_map="auto")

    print("中文工具调用 demo。输入 exit 退出。")
    while True:
        text = input("用户> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if args.mock:
            payload = mock_predict(text)
        else:
            prompt = build_prompt([{"role": "user", "content": text}], TOOLS)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
            payload = parse_json_response(response)
        print("模型>", json.dumps(payload, ensure_ascii=False))
        for call in payload.get("tool_calls", []):
            print("工具>", json.dumps(execute_tool_call(call), ensure_ascii=False))


if __name__ == "__main__":
    main()
