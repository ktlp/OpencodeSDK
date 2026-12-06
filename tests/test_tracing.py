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


def test_new_run_without_id_supersedes_an_open_one():
    fb, tb = build()
    feed(tb, run_started(id=None), run_started(id=None))
    first, second = fb.named("prompt")
    assert first["error"] == "superseded" and second["end"] is None


# ---- edge cases ---------------------------------------------------------------
def test_late_turn_ends_its_own_run_not_the_next_one():
    fb, tb = build()
    feed(tb, run_started(id="a"), run_started(origin="compact", text=None, id="b"),
         rec("turn", run_id="a", text="hello", completed=True), rec("compact", run_id="b", text="summary", tokens={}))
    [prompt], [compact] = fb.named("prompt"), fb.named("compact")
    assert prompt["error"] is None and prompt["outputs"] == {"text": "hello", "completed": True}
    assert compact["error"] is None and compact["outputs"]["text"] == "summary"


def test_ending_record_for_another_run_is_ignored():
    fb, tb = build()
    feed(tb, run_started(id="a"), rec("turn", run_id="zzz", text="stale", completed=True))
    assert fb.named("prompt")[0]["end"] is None


def test_closed_ends_runs_still_waiting_for_their_turn():
    fb, tb = build()
    feed(tb, run_started(id="a"), run_started(id="b"), rec("closed", reason="session closed"))
    assert [r["error"] for r in fb.named("prompt")] == ["session closed", "session closed"]


def test_backend_error_while_ending_does_not_break_later_runs():
    class Flaky(FakeBackend):
        fail = True

        def end_span(self, span, **kw):
            if self.fail:
                self.fail = False
                raise ConnectionError("mlflow blip")
            super().end_span(span, **kw)

    fb = Flaky()
    tb = TraceBuilder(SID, fb)
    feed(tb, run_started(id="a"), step_started())
    try:
        tb.record(rec("turn", run_id="a", text="x", completed=True))
    except ConnectionError:
        pass
    feed(tb, run_started(id="b"), rec("turn", run_id="b", text="second", completed=True))
    first, second = fb.named("prompt")
    assert first["outputs"] == {"text": "x", "completed": True} and first["error"] is None  # outcome kept
    assert second["end"] and second["outputs"]["text"] == "second" and second["error"] is None


def test_input_tokens_include_cache_reads_and_writes():
    fb, tb = build()
    feed(tb, run_started(), step_started(),
         step_ended(tokens={"input": 10, "output": 5, "reasoning": 0, "cache": {"read": 100, "write": 7}}))
    usage = fb.named("gpt-x")[0]["attributes"]["mlflow.chat.tokenUsage"]
    assert usage == {"input_tokens": 117, "output_tokens": 5, "total_tokens": 122}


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


# ---- subagents -----------------------------------------------------------------
def subagent_launch(call="c1", child="ses_child", prompt="do it", mid="m1"):
    """The parent's step with a `subagent` tool call that launches `child`."""
    return [step_started(mid=mid),
            *tool_events(call=call, mid=mid, name="subagent",
                         input={"agent": "general", "description": "bg", "prompt": prompt}),
            erec("session.tool.progress", created=1650, assistantMessageID=mid, id=call,
                 metadata={"sessionID": child, "status": "running"}),
            tool_success(call=call, mid=mid)]


def job_rec(status, jid="job_1", child="ses_child", sid=SID, started=2000, completed=None, kind="subagent"):
    info = {"kind": kind, "id": jid, "sessionID": sid, "status": status,
            "time": {"started": started, **({"completed": completed} if completed else {})},
            "childSessionID": child, "agent": "general", "description": "bg"}
    return rec("event", event={"id": "evt_j", "type": "experimental.job.updated", "created": completed or started,
                               "data": {"info": info}})


def child_step(child="ses_child", mid="m_c", text="built"):
    return [step_started(mid=mid, sid=child, started=2100),
            erec("session.text.ended", child, created=2200, assistantMessageID=mid, ordinal=0, text=text),
            step_ended(mid=mid, sid=child, created=2300)]


def test_subagent_job_is_an_agent_span_with_its_steps():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch(), job_rec("running"), *child_step(),
         job_rec("completed", completed=2400))
    [run], [sub] = fb.named("prompt"), fb.named("subagent: bg")
    assert sub["type"] == "AGENT" and sub["parent"] == run["id"] and sub["start"] == 2000 * MS
    assert sub["inputs"] == {"agent": "general", "prompt": "do it"}
    assert sub["attributes"]["opencode.child_session"] == "ses_child"
    assert sub["attributes"]["opencode.job_id"] == "job_1" and sub["attributes"]["opencode.agent"] == "general"
    assert sub["outputs"] == {"text": "built"} and sub["error"] is None and sub["end"] == 2400 * MS
    child_steps = [s for s in fb.spans if s["type"] == "LLM" and s["parent"] == sub["id"]]
    assert len(child_steps) == 1 and "mlflow.chat.tokenUsage" in child_steps[0]["attributes"]


def test_subagent_tool_call_carries_child_session():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch())
    [step], [tool] = fb.named("gpt-x"), fb.named("subagent")
    assert tool["attributes"]["opencode.child_session"] == "ses_child" and tool["parent"] == step["id"]


def test_follow_up_round_is_a_second_span():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch(), job_rec("running"), job_rec("completed", completed=2400),
         job_rec("running", jid="job_2", started=2500), job_rec("completed", jid="job_2", completed=2600))
    subs = fb.named("subagent: bg")
    assert [s["attributes"]["opencode.job_id"] for s in subs] == ["job_1", "job_2"]
    assert {s["attributes"]["opencode.child_session"] for s in subs} == {"ses_child"}
    assert all(s["end"] and s["error"] is None for s in subs)


def test_nested_subagent_nests_under_its_parent_subagent():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch(), job_rec("running"),
         job_rec("running", jid="job_2", sid="ses_child", child="ses_grand", started=2100),
         *child_step(child="ses_grand", mid="m_g"))
    outer, inner = fb.named("subagent: bg")
    assert inner["parent"] == outer["id"]
    [grand_step] = [s for s in fb.spans if s["type"] == "LLM" and s["parent"] == inner["id"]]
    assert grand_step["end"]


def test_failed_subagent_is_error_but_run_is_not():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch(), job_rec("running"), job_rec("failed", completed=2400),
         rec("turn", text="it failed", completed=True))
    assert fb.named("subagent: bg")[0]["error"] == "subagent failed"
    assert fb.named("prompt")[0]["error"] is None


def test_unknown_job_end_is_ignored():
    fb, tb = build()
    feed(tb, run_started(), job_rec("completed", jid="job_9", completed=2400), rec("turn", text="", completed=True))
    assert [s["name"] for s in fb.spans] == ["prompt"]


def test_shell_jobs_are_ignored():
    fb, tb = build()
    feed(tb, run_started(), job_rec("running", kind="shell"), job_rec("completed", kind="shell", completed=2400))
    assert [s["name"] for s in fb.spans] == ["prompt"]


def test_turn_ends_running_subagent_as_unfinished():
    fb, tb = build()
    feed(tb, run_started(), *subagent_launch(), job_rec("running"), rec("turn", text="", completed=True))
    assert fb.named("subagent: bg")[0]["error"] == "unfinished"


def test_interrupt_is_a_marker_on_the_run():
    fb, tb = build()
    feed(tb, run_started(), rec("interrupt", cancel_background=True, jobs=["job_1"]))
    [event] = fb.named("prompt")[0]["events"]
    assert event["name"] == "interrupt" and event["attributes"]["jobs"] == ["job_1"]
