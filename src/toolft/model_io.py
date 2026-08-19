from __future__ import annotations

import json
from typing import Any

from .schema import normalize_tool_call


SYSTEM_PROMPT = (
    "你是一个中文工具调用助手。根据用户请求和可用工具，输出严格 JSON。"
    "只输出一个 JSON 对象，不要代码块，不要解释，不要多余文字。"
    "如果需要调用工具，输出 {\"tool_calls\":[{\"name\":\"工具名\",\"arguments\":{...}}]}。"
    "如果不需要工具，输出 {\"tool_calls\":[],\"final\":\"回答内容\"}。"
)
CHAT_PREFIX = "<|im_start|>"
CHAT_SUFFIX = "<|im_end|>"


def render_tools(tools: list[dict[str, Any]]) -> str:
    return json.dumps(tools, ensure_ascii=False, indent=2)


def _stringify_message_part(part: Any) -> str:
    if isinstance(part, dict):
        role = part.get("role") or part.get("from")
        content = part.get("content") or part.get("value") or part.get("text") or part.get("query") or ""
        return f"{role}: {content}" if role else str(content)
    if isinstance(part, list):
        return " ".join(_stringify_message_part(item) for item in part)
    return str(part)


def normalize_messages(messages: Any) -> list[dict[str, str]]:
    if messages is None:
        return [{"role": "user", "content": ""}]
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, dict):
        role = messages.get("role") or messages.get("from") or "user"
        content = messages.get("content") or messages.get("value") or messages.get("text") or messages.get("query") or ""
        return [{"role": str(role), "content": str(content)}]
    if not isinstance(messages, list):
        return [{"role": "user", "content": str(messages)}]

    normalized = []
    for item in messages:
        if isinstance(item, dict):
            role = item.get("role") or item.get("from") or "user"
            content = item.get("content") or item.get("value") or item.get("text") or item.get("query") or ""
        elif isinstance(item, list):
            role = "user"
            content = " ".join(_stringify_message_part(part) for part in item)
        else:
            role = "user"
            content = str(item)
        normalized.append({"role": str(role), "content": str(content)})
    return normalized or [{"role": "user", "content": ""}]


def build_prompt(messages: Any, tools: list[dict[str, Any]]) -> str:
    parts = [
        f"{CHAT_PREFIX}system",
        SYSTEM_PROMPT,
        "可用工具：",
        render_tools(tools),
        CHAT_SUFFIX,
    ]
    for message in normalize_messages(messages):
        parts.extend([f"{CHAT_PREFIX}{message['role']}", message["content"], CHAT_SUFFIX])
    parts.extend([f"{CHAT_PREFIX}assistant", ""])
    return "\n".join(parts)


def _extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            payload, end = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return stripped[idx : idx + end]
    return stripped


def parse_json_response(text: str) -> dict[str, Any]:
    text = _extract_json_object(text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {"tool_calls": [], "parse_error": text}
    if not isinstance(payload, dict):
        return {"tool_calls": [], "parse_error": text}
    if not payload.get("tool_calls") and (
        payload.get("name") or payload.get("tool_name") or payload.get("function")
    ):
        payload["tool_calls"] = [normalize_tool_call(payload)]
        payload.pop("name", None)
        payload.pop("tool_name", None)
        payload.pop("function", None)
        payload.pop("arguments", None)
        payload.pop("parameters", None)
    payload.setdefault("tool_calls", [])
    return payload
