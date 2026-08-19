from scripts.prepare_data import convert_xlam_row


def test_convert_xlam_row_normalizes_nested_query_messages():
    row = convert_xlam_row(
        {
            "id": "nested-query",
            "query": [["user", "book a flight"], {"role": "assistant", "content": "Which city?"}],
            "tools": [],
            "answers": [],
        }
    )

    assert row["messages"] == [
        {"role": "user", "content": "user book a flight"},
        {"role": "assistant", "content": "Which city?"},
    ]
