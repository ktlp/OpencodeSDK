"""TraceBuilder: session log records -> spans, against an in-memory backend."""
from opencode_client.tracing import TraceBuilder

from .fakes import SID, FakeBackend, erec, rec

MS = 1_000_000
TOKENS = {"input": 10, "output": 5, "reasoning": 2, "cache": {"read": 0, "write": 0}}


def build():
    fb = FakeBackend()
    return fb, TraceBuilder(SID, fb)


def feed(tb, *records):
    for r in records:
        tb.record(r)


def run_started(origin="prompt", text="hi", id="msg_1"):
    return rec("run.started", origin=origin, id=id, text=text)


def step_started(mid="m1", sid=SID, model="gpt-x", started=1000):
    return erec("session.step.started", sid, created=started + 1, assistantMessageID=mid, agent="build",
                model={"id": model, "providerID": "openai"}, started=started)


def step_ended(mid="m1", sid=SID, created=3000, tokens=TOKENS, cost=0.5):
    return erec("session.step.ended", sid, created=created, assistantMessageID=mid, finish="stop",
                tokens=tokens, cost=cost)


def tool_events(call="c1", mid="m1", name="shell", input=None, sid=SID):
    return [erec("session.tool.input.started", sid, created=1500, assistantMessageID=mid, id=call, name=name),
            erec("session.tool.called", sid, created=1600, assistantMessageID=mid, id=call,
                 input=input or {"command": "ls"})]


def tool_success(call="c1", mid="m1", sid=SID):
    return erec("session.tool.success", sid, created=1700, assistantMessageID=mid, id=call,
                content=[{"type": "text", "text": "out"}], metadata={"exit": 0})


def test_prompt_run_is_a_root_agent_span():
    fb, tb = build()
    feed(tb, run_started(), rec("turn", text="hello", completed=True, tokens=TOKENS, cost=0.5))
    [run] = fb.named("prompt")
    assert run["type"] == "AGENT" and run["parent"] is None and run["inputs"] == {"text": "hi"}
    assert run["metadata"] == {"mlflow.trace.session": SID}
    assert run["outputs"] == {"text": "hello", "completed": True} and run["error"] is None and run["end"]
    assert run["attributes"]["opencode.tokens"] == TOKENS and run["tags"] is None


def test_failed_turn_marks_run_error():
    fb, tb = build()
    feed(tb, run_started(), rec("turn", error={"type": "provider.quota", "message": "limit"}))
    feed(tb, run_started(), rec("turn", error={"type": "session.interrupted"}))
    assert [r["error"] for r in fb.named("prompt")] == ["limit", "session.interrupted"]


def test_step_span_has_reasoning_text_tokens_and_cost():
    fb, tb = build()
    feed(tb, run_started(), step_started(),
         erec("session.reasoning.ended", assistantMessageID="m1", ordinal=0, text="think"),
         erec("session.text.ended", assistantMessageID="m1", ordinal=0, text="a"),
         erec("session.text.ended", assistantMessageID="m1", ordinal=1, text="b"),
         step_ended())
    [run], [step] = fb.named("prompt"), fb.named("gpt-x")
    assert step["type"] == "LLM" and step["parent"] == run["id"] and step["start"] == 1000 * MS
    assert step["outputs"] == {"reasoning": "think", "text": "a\nb"} and step["end"] == 3000 * MS
    assert step["attributes"]["mlflow.chat.tokenUsage"] == {"input_tokens": 10, "output_tokens": 5,
                                                            "total_tokens": 15}
    assert step["attributes"]["mlflow.llm.cost"] == {"total_cost": 0.5}
    assert step["attributes"]["opencode.finish"] == "stop" and step["error"] is None


def test_failed_step_is_error():
    fb, tb = build()
    feed(tb, run_started(), step_started(),
         erec("session.step.failed", assistantMessageID="m1", error={"type": "x", "message": "boom"}))
    assert fb.named("gpt-x")[0]["error"] == "boom"


def test_tool_span_nests_under_its_step_with_input_and_output():
    fb, tb = build()
    feed(tb, run_started(), step_started(), *tool_events(), tool_success())
    [step], [tool] = fb.named("gpt-x"), fb.named("shell")
    assert tool["type"] == "TOOL" and tool["parent"] == step["id"] and tool["start"] == 1500 * MS
    assert tool["inputs"] == {"command": "ls"} and tool["end"] == 1700 * MS
    assert tool["outputs"] == {"content": [{"type": "text", "text": "out"}], "metadata": {"exit": 0}}


def test_failed_tool_is_error():
    fb, tb = build()
    feed(tb, run_started(), step_started(), *tool_events(),
         erec("session.tool.failed", assistantMessageID="m1", id="c1", error={"message": "denied"}))
    assert fb.named("shell")[0]["error"] == "denied"


def test_markers_are_events_on_the_run():
    fb, tb = build()
    feed(tb, run_started(), rec("inject.queued", id="i1", text="fyi", wake=False), rec("inject.delivered", id="i1"),
         rec("auto_continue", attempt=1, message="go"))
    [run] = fb.named("prompt")
    assert [e["name"] for e in run["events"]] == ["inject.queued", "inject.delivered", "auto_continue"]
    assert run["events"][0]["attributes"] == {"id": "i1", "text": "fyi", "wake": False}
    assert run["events"][2]["attributes"] == {"attempt": 1, "message": "go"}


def test_records_outside_a_run_are_ignored():
    fb, tb = build()
    feed(tb, rec("inject.queued", id="i1", text="fyi", wake=False), step_started(), *tool_events(),
         tool_success(), step_ended(), rec("turn", text="x", completed=True))
    assert fb.spans == []


def test_turn_ends_open_children_as_unfinished():
    fb, tb = build()
    feed(tb, run_started(), step_started(), *tool_events(), rec("turn", text="x", completed=True))
    [run], [step], [tool] = fb.named("prompt"), fb.named("gpt-x"), fb.named("shell")
    assert tool["error"] == "unfinished" and step["error"] == "unfinished" and run["error"] is None
    assert fb.ended == [tool["id"], step["id"], run["id"]]


def test_closed_ends_everything_with_reason():
    fb, tb = build()
    feed(tb, run_started(), step_started(), rec("closed", reason="session closed"))
    assert fb.named("prompt")[0]["error"] == "session closed"
    assert fb.named("gpt-x")[0]["error"] == "session closed"
    feed(tb, rec("turn", text="late", completed=True))  # nothing left open: ignored
    assert len(fb.ended) == 2


def test_new_run_supersedes_an_open_one():
    fb, tb = build()
    feed(tb, run_started(id="a"), run_started(id="b"))
    first, second = fb.named("prompt")
    assert first["error"] == "superseded" and second["end"] is None


def test_compact_run():
    fb, tb = build()
    feed(tb, run_started(origin="compact", text=None, id=None), rec("compact", text="summary", tokens=TOKENS))
    feed(tb, run_started(origin="compact", text=None, id=None),
         rec("compact", error={"type": "provider.quota", "message": "limit"}))
    ok, failed = fb.named("compact")
    assert ok["type"] == "AGENT" and ok["outputs"] == {"text": "summary", "tokens": TOKENS} and ok["error"] is None
    assert failed["error"] == "limit"


def test_fork_tags_later_runs():
    fb, tb = build()
    feed(tb, rec("fork", parent=SID, child="ses_c", before=None), run_started(), rec("turn", text="", completed=True))
    feed(tb, rec("fork", parent="ses_p", child=SID, before=None), run_started())
    untagged, tagged = fb.named("prompt")
    assert untagged["tags"] is None and tagged["tags"] == {"opencode.fork_of": "ses_p"}


def test_unknown_ids_are_ignored():
    fb, tb = build()
    feed(tb, run_started(), step_ended(mid="m9"), tool_success(call="c9", mid="m9"),
         erec("session.text.ended", assistantMessageID="m9", ordinal=0, text="x"),
         erec("session.step.failed", assistantMessageID="m9", error={"type": "x"}),
         erec("session.tool.failed", assistantMessageID="m9", id="c9", error={"type": "x"}),
         rec("turn", text="ok", completed=True))
    assert [s["name"] for s in fb.spans] == ["prompt"] and fb.named("prompt")[0]["error"] is None


def test_repeated_start_events_do_not_duplicate_spans():
    fb, tb = build()
    feed(tb, run_started(), step_started(), step_started(), *tool_events(), *tool_events())
    assert len(fb.named("gpt-x")) == 1 and len(fb.named("shell")) == 1
