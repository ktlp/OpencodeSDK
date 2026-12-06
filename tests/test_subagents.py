"""Subagent logging, subagent handles, agent sessions, agent config and the log viewer (no network)."""
import asyncio
import json

import pytest

from opencode_client import Agent, may_launch, read_only, write_config, write_only_in
from opencode_client.agents import config, rule
from opencode_client.logview import thinking, timeline
from opencode_client.session import Session

from .fakes import ASSISTANT, SID, FakeServer, ev, feed, job, make_session, run_events, settle, start_prompt


def reasoning_msg(mid: str, text: str, thought: str, created: int = 1) -> dict:
    msg = ASSISTANT(mid, text, created)
    msg["content"].insert(0, {"type": "reasoning", "text": thought})
    msg["tokens"]["reasoning"] = 7
    return msg


async def test_subagent_round_is_logged_with_its_thinking(tmp_path):
    srv, _, session = make_session(tmp_path)
    srv.session_messages["ses_child"] = [reasoning_msg("msg_c1", "child answer", "child thought")]
    task, mid = await start_prompt(srv, session)
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid), job("running"), ev("session.execution.succeeded"))
    bg_result = {"type": "synthetic", "payload": {"text": '<background-result kind="subagent">ok'}}
    srv.messages = [ASSISTANT("msg_root", "root answer")]
    await feed(session, ev("session.inbox.enqueued", inboxID="msg_bg", item=bg_result), job("completed"),
               ev("session.execution.started"), ev("session.inbox.delivered", inboxID="msg_bg"),
               ev("session.execution.succeeded"))
    turn = await asyncio.wait_for(task, 2)
    [record] = [r for r in session.log.read() if r["kind"] == "subagent.turn"]
    assert record["child"] == "ses_child" and record["agent"] == "general"
    assert record["reasoning"] == "child thought" and record["text"] == "child answer"
    assert record["tokens"]["reasoning"] == 7 and "messages" not in record
    assert [s["child"] for s in turn.subagents] == ["ses_child"]
    kinds = [r["kind"] for r in session.log.read()]
    assert kinds.index("subagent.turn") < kinds.index("turn")  # logged before the run's turn
    assert "subagents" not in [r for r in session.log.read() if r["kind"] == "turn"][0]


async def test_follow_up_round_logs_only_new_messages(tmp_path):
    srv, _, session = make_session(tmp_path)
    srv.session_messages["ses_child"] = [ASSISTANT("msg_c1", "first")]
    await feed(session, job("running"), job("completed"))
    await settle(session)
    srv.session_messages["ses_child"] = [ASSISTANT("msg_c2", "second", 2), ASSISTANT("msg_c1", "first")]
    await feed(session, job("running"), job("completed"))
    await settle(session)
    texts = [r["text"] for r in session.log.read() if r["kind"] == "subagent.turn"]
    assert texts == ["first", "second"]


async def test_subagent_handle_injects_into_the_child(tmp_path):
    srv, server, session = make_session(tmp_path)
    await feed(session, job("running"))
    child = await session.subagent(session.background_jobs()[0])
    assert isinstance(child, Session) and child.id == "ses_child"
    assert await session.subagent("ses_child") is child  # cached
    await child.inject("steer the child")
    [body] = srv.posts("/api/session/ses_child/prompt")
    assert body["text"] == "steer the child" and body["delivery"] == "steer"
    with pytest.raises(ValueError):
        await session.subagent("ses_unknown")
    session.close()
    assert child._fatal is not None  # closing the parent closes its handles


async def test_subagent_handle_inject_interrupt_does_not_cancel_the_subagent(tmp_path):
    # OpenCode cancels a subagent's background job when its session is interrupted (even with
    # resume=true): its parent would get a "cancelled" result while the subagent kept working.
    srv, _, session = make_session(tmp_path)
    await feed(session, job("running"))
    child = await session.subagent("ses_child")
    await feed(child, ev("session.execution.started", "ses_child"))
    mid = await asyncio.wait_for(child.inject("stop that, do X", interrupt=True), 2)
    [body] = srv.posts("/api/session/ses_child/prompt")
    assert body["id"] == mid and body["delivery"] == "steer"  # still delivered, at the next step
    assert srv.posts("/api/session/ses_child/interrupt") == []
    assert any(r["kind"] == "inject.interrupt_skipped" for r in child.log.read())


async def test_server_session_with_agent_skips_server_model(tmp_path):
    srv, server, _ = make_session(tmp_path)
    s = await server.session(agent="lead")
    assert srv.posts("/api/session")[-1] == {"agent": "lead"}
    assert srv.posts(f"/api/session/{SID}/model") == []
    await server.session(agent="lead", model="opencode-go/glm-5.4#high")
    assert srv.posts(f"/api/session/{SID}/model")[-1] == {
        "model": {"providerID": "opencode-go", "id": "glm-5.4", "variant": "high"}}
    with pytest.raises(ValueError):
        await server.session(s.id, agent="lead")


def test_agent_config_and_permission_helpers(tmp_path):
    agents = [
        Agent("lead", "Coordinates", mode="primary", model="opencode-go/glm-5.4#low",
              permissions=write_only_in("reports/") + may_launch("reader")),
        Agent("reader", "Reads", prompt="Read carefully.", model="opencode-go/kimi-k3.1-pro#high",
              permissions=read_only(), steps=5),
    ]
    path = write_config(tmp_path, agents, subagent_depth=2, permissions=[rule("webfetch", "*", "deny")])
    cfg = json.loads(path.read_text())
    assert cfg["experimental"] == {"subagent_depth": 2}
    assert cfg["permissions"] == [{"action": "webfetch", "resource": "*", "effect": "deny"}]
    lead, reader = cfg["agents"]["lead"], cfg["agents"]["reader"]
    assert lead["mode"] == "primary" and lead["model"] == "opencode-go/glm-5.4#low"
    assert lead["permissions"] == [
        {"action": "edit", "resource": "*", "effect": "deny"},
        {"action": "edit", "resource": "reports/*", "effect": "allow"},  # last match wins: allowed
        {"action": "subagent", "resource": "*", "effect": "deny"},
        {"action": "subagent", "resource": "reader", "effect": "allow"},
    ]
    assert reader["system"] == "Read carefully." and reader["steps"] == 5 and reader["mode"] == "subagent"
    with pytest.raises(ValueError):
        config([Agent("a", "x"), Agent("a", "y")])


def _event_record(type_, sid, ts="2026-12-06T10:00:00+00:00", **data):
    return {"ts": ts, "kind": "event", "event": {"type": type_, "data": {"sessionID": sid, **data}}}


def test_logview_names_sessions_and_counts_thinking():
    model = {"providerID": "opencode-go", "id": "glm-5.4", "variant": "high"}
    records = [
        {"ts": "2026-12-06T10:00:00+00:00", "kind": "run.started", "origin": "prompt", "text": "go"},
        _event_record("session.step.started", "ses_root", agent="lead", model=model),
        _event_record("session.reasoning.ended", "ses_root", text="root thinks"),
        {"ts": "2026-12-06T10:00:01+00:00", "kind": "event", "event": {"type": "experimental.job.updated", "data": {
            "info": {"sessionID": "ses_root", "childSessionID": "ses_kid", "agent": "analyst", "status": "running"}}}},
        _event_record("session.step.started", "ses_kid", agent="analyst", model=model),
        _event_record("session.reasoning.ended", "ses_kid", ts="2026-12-06T10:00:02+00:00", text="kid thinks hard"),
        _event_record("session.step.ended", "ses_kid", tokens={"reasoning": 11, "output": 3}),
        _event_record("session.step.ended", "ses_root", tokens={"reasoning": 4, "output": 2}),
    ]
    stats = thinking(records, "logs/ses_root.jsonl")
    assert stats["ses_root"]["name"] == "root (lead)" and stats["ses_root"]["chars"] == len("root thinks")
    assert stats["ses_kid"]["name"] == "analyst" and stats["ses_kid"]["reasoning_tokens"] == 11
    assert stats["ses_kid"]["models"] == ["opencode-go/glm-5.4#high"]
    lines = timeline(records, "logs/ses_root.jsonl")
    assert any("analyst" in line and "[thinking] kid thinks hard" in line for line in lines)
    assert not any("[thinking]" in line for line in timeline(records, "logs/ses_root.jsonl", show_thinking=False))
