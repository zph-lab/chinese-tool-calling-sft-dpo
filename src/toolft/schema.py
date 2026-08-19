from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolExample:
    id: str
    messages: list[dict[str, str]]
    tools: list[dict[str, Any]]
    answer: dict[str, Any]


def normalize_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("arguments") or call.get("parameters") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"value": args}
    return {
        "name": str(call.get("name") or call.get("tool_name") or call.get("function") or ""),
        "arguments": dict(args or {}),
    }


def extract_tool_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    answer = payload.get("answer", payload)
    if isinstance(answer, str):
        try:
            answer = json.loads(answer)
        except json.JSONDecodeError:
            return []
    if not isinstance(answer, dict):
        return []
    calls = answer.get("tool_calls") or answer.get("tools") or answer.get("answers") or []
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except json.JSONDecodeError:
            return []
    if not calls and (answer.get("name") or answer.get("tool_name") or answer.get("function")):
        return [normalize_tool_call(answer)]
    if not isinstance(calls, list):
        return []
    return [normalize_tool_call(call) for call in calls if isinstance(call, dict)]


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return []
    if isinstance(tools, dict):
        tools = [tools]
    if not isinstance(tools, list):
        return []

    normalized = []
    for tool in tools:
        if isinstance(tool, str):
            try:
                tool = json.loads(tool)
            except json.JSONDecodeError:
                continue
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        name = tool.get("name") or tool.get("tool_name") or function.get("name")
        description = tool.get("description") or function.get("description") or ""
        parameters = tool.get("parameters") or function.get("parameters") or {}
        normalized.append({"name": str(name or ""), "description": str(description), "parameters": parameters})
    return [tool for tool in normalized if tool["name"]]


def tool_names(tools: list[dict[str, Any]]) -> set[str]:
    return {str(tool.get("name", "")) for tool in tools}


def required_args(tool: dict[str, Any]) -> set[str]:
    params = tool.get("parameters") or {}
    required = params.get("required") or []
    return {str(item) for item in required}


def validate_tool_calls(example: dict[str, Any], calls: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    available = {tool.get("name"): tool for tool in normalize_tools(example.get("tools", []))}
    for idx, call in enumerate(calls):
        name = call.get("name")
        if name not in available:
            errors.append(f"call[{idx}] unknown tool: {name}")
            continue
        args = call.get("arguments") or {}
        missing = required_args(available[name]) - set(args)
        if missing:
            errors.append(f"call[{idx}] missing arguments: {sorted(missing)}")
    return errors
