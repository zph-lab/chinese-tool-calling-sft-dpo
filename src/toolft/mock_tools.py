from __future__ import annotations

from typing import Any


def get_weather(city: str, date: str) -> dict[str, Any]:
    return {"city": city, "date": date, "forecast": "多云", "temperature": "22-28C"}


def create_reminder(time: str, content: str) -> dict[str, Any]:
    return {"time": time, "content": content, "status": "created"}


TOOLS = {
    "get_weather": get_weather,
    "create_reminder": create_reminder,
}


def execute_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    name = call.get("name")
    args = call.get("arguments") or {}
    if name not in TOOLS:
        return {"error": f"unknown tool: {name}"}
    try:
        return TOOLS[name](**args)
    except TypeError as exc:
        return {"error": str(exc)}
