from toolft.model_io import build_prompt, normalize_messages, parse_json_response


def test_parse_json_response_wraps_top_level_tool_call():
    text = '{"name":"is_armstrong_number","arguments":{"num":54748},"tool_calls":[]}'

    payload = parse_json_response(text)

    assert payload == {
        "tool_calls": [{"name": "is_armstrong_number", "arguments": {"num": 54748}}],
    }


def test_normalize_messages_handles_nested_lists():
    messages = normalize_messages([["user", {"role": "assistant", "content": "Which city?"}]])

    assert messages == [{"role": "user", "content": "user assistant: Which city?"}]


def test_build_prompt_handles_non_dict_messages():
    prompt = build_prompt([["user", "book a flight"]], [])

    assert "<|im_start|>system" in prompt
    assert "<|im_start|>assistant" in prompt
    assert prompt.endswith("\n")


def test_parse_json_response_recovers_embedded_payload():
    text = "noise before {\"tool_calls\":[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"上海\"}}]} noise after"

    payload = parse_json_response(text)

    assert payload["tool_calls"][0]["name"] == "get_weather"
