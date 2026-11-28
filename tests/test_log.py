from datetime import datetime

from opencode_client.log import SessionLog


def test_write_appends_json_lines(tmp_path):
    log = SessionLog(tmp_path / "ses_x.jsonl")
    log.write("turn", text="hello", tokens={"input": 3})
    log.write("event", event={"type": "session.idle"})

    records = log.read()

    assert len(records) == 2
    assert records[0]["kind"] == "turn"
    assert records[0]["text"] == "hello"
    assert records[0]["tokens"] == {"input": 3}
    datetime.fromisoformat(records[0]["ts"])
    assert records[1]["kind"] == "event"


def test_creates_parent_dirs(tmp_path):
    log = SessionLog(tmp_path / "a" / "b" / "ses_y.jsonl")
    log.write("fork", parent="ses_1")
    assert log.read()[0]["parent"] == "ses_1"
