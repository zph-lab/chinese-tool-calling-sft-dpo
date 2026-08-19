from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from scripts.demo_cli import mock_predict
from toolft.mock_tools import execute_tool_call


def respond(text: str) -> str:
    payload = mock_predict(text)
    tool_results = [execute_tool_call(call) for call in payload.get("tool_calls", [])]
    return json.dumps({"model": payload, "tools": tool_results}, ensure_ascii=False, indent=2)


def main() -> None:
    import gradio as gr

    demo = gr.Interface(
        fn=respond,
        inputs=gr.Textbox(label="中文请求", placeholder="帮我查一下上海明天的天气"),
        outputs=gr.Code(label="工具调用结果", language="json"),
        title="中文工具调用微调 Demo",
    )
    demo.launch()


if __name__ == "__main__":
    main()
