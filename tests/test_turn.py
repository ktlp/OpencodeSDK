"""Messages are newest first, as GET /api/session/{id}/message returns them."""
from opencode_client.turn import RunError, Turn


def asst(mid, created, content, tokens=None, cost=0.0):
    return {"type": "assistant", "id": mid, "time": {"created": created}, "content": content,
            "tokens": tokens or {"input": 1, "output": 2, "reasoning": 0, "cache": {"read": 0, "write": 0}},
            "cost": cost}


MSGS = [
    {"type": "idle", "id": "msg_i", "time": {"created": 40}, "outcome": "succeeded"},
    asst("msg_b", 30, [{"type": "text", "text": "done"}],
         {"input": 5, "output": 1, "reasoning": 3, "cache": {"read": 7, "write": 0}}, 0.5),
    {"type": "synthetic", "id": "msg_s", "time": {"created": 20}},
    asst("msg_a", 10, [{"type": "reasoning", "text": "**Plan**"}, {"type": "reasoning", "text": ""},
                       {"type": "tool", "id": "call_1", "name": "shell",
                        "state": {"status": "completed", "input": {"command": "ls"}, "content": []}},
                       {"type": "text", "text": "listing"}]),
]


def test_from_messages_orders_oldest_first_and_keeps_only_assistant():
    turn = Turn.from_messages(MSGS)
    assert turn.message_ids == ["msg_a", "msg_b"]
    assert turn.text == "listing\ndone"
    assert turn.reasoning == "**Plan**"
    assert turn.tool_calls == [{"id": "call_1", "name": "shell", "status": "completed", "input": {"command": "ls"}}]
    assert turn.tokens == {"input": 6, "output": 3, "reasoning": 3, "cache": {"read": 7, "write": 0}}
    assert turn.cost == 0.5 and turn.completed is True


def test_incomplete_flag_and_record():
    rec = Turn.from_messages(MSGS, completed=False).to_record()
    assert rec["completed"] is False and rec["message_ids"] == ["msg_a", "msg_b"] and len(rec["messages"]) == 2


def test_run_error_message():
    assert str(RunError({"type": "provider.free-limit", "retryAfterMs": 5})) == "provider.free-limit"
    assert str(RunError({"type": "x", "message": "quota"})) == "quota"
