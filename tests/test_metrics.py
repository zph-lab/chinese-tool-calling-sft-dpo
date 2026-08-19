from toolft.metrics import score_examples


def test_score_accepts_top_level_tool_call_shape():
    refs = [
        {
            "id": "1",
            "tools": [{"name": "is_armstrong_number", "parameters": {"required": ["num"]}}],
            "answer": {"tool_calls": [{"name": "is_armstrong_number", "arguments": {"num": 54748}}]},
        }
    ]
    preds = [{"id": "1", "name": "is_armstrong_number", "arguments": {"num": 54748}, "tool_calls": []}]

    scores = score_examples(preds, refs)

    assert scores["tool_name_exact"] == 1
    assert scores["arguments_em"] == 1
    assert scores["full_match"] == 1


def test_score_exact_match():
    refs = [
        {
            "id": "1",
            "tools": [{"name": "get_weather", "parameters": {"required": ["city"]}}],
            "answer": {"tool_calls": [{"name": "get_weather", "arguments": {"city": "上海"}}]},
        }
    ]
    preds = [{"id": "1", "tool_calls": [{"name": "get_weather", "arguments": {"city": "上海"}}]}]
    scores = score_examples(preds, refs)
    assert scores["tool_name_exact"] == 1
    assert scores["arguments_em"] == 1
    assert scores["executable_success"] == 1


def test_score_missing_argument_fails_execution():
    refs = [
        {
            "id": "1",
            "tools": [{"name": "get_weather", "parameters": {"required": ["city", "date"]}}],
            "answer": {"tool_calls": [{"name": "get_weather", "arguments": {"city": "上海", "date": "明天"}}]},
        }
    ]
    preds = [{"id": "1", "tool_calls": [{"name": "get_weather", "arguments": {"city": "上海"}}]}]
    scores = score_examples(preds, refs)
    assert scores["tool_name_exact"] == 1
    assert scores["arguments_em"] == 0
    assert scores["executable_success"] == 0
