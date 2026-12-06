"""Resilience: failed runs are continued (retry, fallback models), stalls, failed subagents, server exits."""
import asyncio

import pytest

from opencode_client import Resilience, RunError
from opencode_client.resilience import Chain, classify

from .fakes import ASSISTANT, SID, ev, feed, make_session, settle, start_prompt, until

PROMPT = f"/api/session/{SID}/prompt"
MODEL = f"/api/session/{SID}/model"
GLM = {"providerID": "opencode-go", "id": "glm-5.4", "variant": "low"}


def fast(**kw) -> Resilience:
    return Resilience(**{"backoff": 0.01, "stall_timeout": None, **kw})


async def start_run(srv, session, mid, model=GLM):
    await feed(session, ev("session.inbox.enqueued", inboxID=mid), ev("session.execution.started"),
               ev("session.inbox.delivered", inboxID=mid), ev("session.step.started", model=model))


async def fail_run(session, error):
    await feed(session, ev("session.step.failed", error=error), ev("session.execution.failed", error=error))


async def next_send(srv, n):
    await until(lambda: len(srv.posts(PROMPT)) >= n)
    return srv.posts(PROMPT)[n - 1]


def test_classify():
    assert classify({"type": "provider.auth", "status": 401}) == "switch"
    assert classify({"type": "provider.internal", "message": "This model is hosted outside Europe"}) == "switch"
    assert classify({"type": "provider.internal", "status": 500}) == "retry"
    assert classify({"type": "provider.rate-limit", "status": 429}) == "retry"
    assert classify({"type": "provider.transport", "message": "Timed out waiting for response headers"}) == "retry"
    assert classify({"type": "provider.context-overflow"}) == "compact"


def test_chain_retries_then_falls_back_and_wraps_around():
    chain = Chain(Resilience(fallback_models=["b/m", "c/m"], attempts=2), "a/m")
    assert chain.next("retry") is None  # second try on a/m
    assert chain.next("retry") == "b/m"
    assert chain.next("switch") == "c/m"
    assert chain.next("switch") == "a/m"  # forever: start over
    assert chain.rounds == 1
    finite = Chain(Resilience(fallback_models=["b/m"], attempts=1, forever=False), "a/m")
    assert finite.next("retry") == "b/m"
    assert finite.next("retry") is False


async def test_failed_run_is_continued_on_the_fallback_model(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(fallback_models=["opencode-go/minimax-m4#medium"],
                                                             attempts=1))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    await fail_run(session, {"type": "provider.internal", "status": 500, "message": "upstream 500"})
    cont = await next_send(srv, 2)
    assert "upstream 500" in cont["text"] and cont["resume"] is True
    assert srv.posts(MODEL)[-1] == {"model": {"providerID": "opencode-go", "id": "minimax-m4", "variant": "medium"}}
    srv.messages = [ASSISTANT("msg_a", "done")]
    await start_run(srv, session, cont["id"], model={"providerID": "opencode-go", "id": "minimax-m4"})
    await feed(session, ev("session.execution.succeeded"))
    turn = await asyncio.wait_for(task, 2)
    assert turn.text == "done"
    [record] = [r for r in session.log.read() if r["kind"] == "recover"]
    assert record["action"] == "retry" and record["model"] == "opencode-go/minimax-m4#medium"
    # the preferred model is restored for the next runs
    assert srv.posts(MODEL)[-1] == {"model": {"providerID": "opencode-go", "id": "glm-5.4", "variant": "low"}}


async def test_permanent_error_switches_model_at_once(tmp_path):
    seen = []
    srv, _, session = make_session(tmp_path, resilience=fast(fallback_models=["opencode-go/kimi-k3.1-pro"],
                                                             attempts=5, on_failure=seen.append))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    await fail_run(session, {"type": "provider.auth", "status": 401, "message": "invalid api key"})
    await next_send(srv, 2)
    assert srv.posts(MODEL)[-1]["model"]["id"] == "kimi-k3.1-pro"
    assert seen and seen[0]["action"] == "switch"
    task.cancel()


async def test_without_forever_the_run_fails_when_every_model_failed(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(attempts=1, forever=False))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    await fail_run(session, {"type": "provider.internal", "status": 500})
    with pytest.raises(RunError):
        await asyncio.wait_for(task, 2)
    assert [r["action"] for r in session.log.read() if r["kind"] == "recover"] == ["give_up"]


async def test_user_interrupt_is_not_recovered(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast())
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    stop = asyncio.create_task(session.interrupt())
    await until(lambda: srv.posts(f"/api/session/{SID}/interrupt"))
    await feed(session, ev("session.execution.interrupted"))
    await asyncio.wait_for(stop, 2)
    with pytest.raises(RunError):
        await asyncio.wait_for(task, 2)
    assert not [r for r in session.log.read() if r["kind"] == "recover"]


async def test_silent_model_call_is_interrupted_and_continued(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(stall_timeout=0.2))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)  # in a step, no tool running, then nothing
    await until(lambda: srv.posts(f"/api/session/{SID}/interrupt"), timeout=5)
    await feed(session, ev("session.execution.interrupted"))
    cont = await next_send(srv, 2)
    assert "silent" in cont["text"]
    assert [r["kind"] for r in session.log.read() if r["kind"] in ("stall", "recover")] == ["stall", "recover"]
    srv.messages = [ASSISTANT("msg_a", "ok")]
    await start_run(srv, session, cont["id"])
    await feed(session, ev("session.execution.succeeded"))
    assert (await asyncio.wait_for(task, 2)).text == "ok"


async def test_a_long_tool_call_is_not_a_stall(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(stall_timeout=0.1))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    await feed(session, ev("session.tool.called", id="call_1", input={}))
    await asyncio.sleep(0.5)
    assert not srv.posts(f"/api/session/{SID}/interrupt")
    task.cancel()


async def test_failed_subagent_is_revived_and_keeps_the_tree_busy(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(fallback_models=["opencode-go/minimax-m4"], attempts=1))
    info = {"kind": "subagent", "id": "ses_kid", "sessionID": SID, "status": "running", "childSessionID": "ses_kid",
            "agent": "helper"}
    await feed(session, {"type": "experimental.job.updated", "data": {"info": info}},
               ev("session.step.started", "ses_kid", model=GLM))
    error = {"type": "provider.auth", "status": 401, "message": "invalid api key"}
    await feed(session, ev("session.execution.failed", "ses_kid", error=error),
               {"type": "experimental.job.updated", "data": {"info": {**info, "status": "error"}}})
    assert not session.idle and session.state.revivals == {"ses_kid"}
    await until(lambda: srv.posts("/api/session/ses_kid/prompt"))
    note = srv.posts(PROMPT)[-1]
    assert "helper" in note["text"] and note["resume"] is False  # the parent is told
    assert srv.posts("/api/session/ses_kid/model")[-1]["model"]["id"] == "minimax-m4"
    assert srv.posts("/api/session/ses_kid/prompt")[-1]["resume"] is True  # the subagent is woken
    srv.session_messages["ses_kid"] = [ASSISTANT("msg_k", "391")]
    result = {"type": "synthetic", "payload": {"text": '<background-result kind="subagent">391', "description": "x",
                                               "metadata": {"childID": "ses_kid", "state": "completed"}}}
    await feed(session, ev("session.inbox.enqueued", inboxID="msg_res", item=result))
    assert "ses_kid" not in session.state.revivals
    await settle(session)
    rounds = [(r["status"], r["text"]) for r in session.log.read() if r["kind"] == "subagent.turn"]
    assert rounds == [("error", ""), ("completed", "391")]  # the failed round, then the revived one


async def test_server_exit_fails_the_run_into_recovery(tmp_path):
    srv, server, session = make_session(tmp_path, resilience=fast())
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    server.healthy.clear()
    await session._server_lost(-9)
    await asyncio.sleep(0.05)
    assert len(srv.posts(PROMPT)) == 1  # waits for the restart
    server.healthy.set()
    await session._notify()
    cont = await next_send(srv, 2)
    assert "exited" in cont["text"]
    task.cancel()


async def test_silent_subagent_is_interrupted_and_revived(tmp_path):
    srv, _, session = make_session(tmp_path, resilience=fast(stall_timeout=0.2))
    task, mid = await start_prompt(srv, session)
    await start_run(srv, session, mid)
    info = {"kind": "subagent", "id": "ses_kid", "sessionID": SID, "status": "running", "childSessionID": "ses_kid",
            "agent": "helper"}
    await feed(session, {"type": "experimental.job.updated", "data": {"info": info}},
               ev("session.execution.started", "ses_kid"), ev("session.execution.succeeded"))
    await until(lambda: srv.posts("/api/session/ses_kid/interrupt"), timeout=5)
    await feed(session, ev("session.execution.interrupted", "ses_kid"))
    await until(lambda: srv.posts("/api/session/ses_kid/prompt"))
    assert srv.posts("/api/session/ses_kid/prompt")[-1]["resume"] is True
    assert "ses_kid" in session.state.revivals
    task.cancel()


async def test_subagents_lost_in_a_crash_are_revived_and_their_stale_jobs_ignored(tmp_path):
    srv, server, session = make_session(tmp_path, resilience=fast())
    info = {"kind": "subagent", "id": "ses_kid", "sessionID": SID, "status": "running", "childSessionID": "ses_kid",
            "agent": "helper"}
    await feed(session, {"type": "experimental.job.updated", "data": {"info": info}})
    server.healthy.clear()
    await session._server_lost(-9)
    assert session._outcome is None  # the root was only waiting: its run is not failed
    assert session.state.revivals == {"ses_kid"} and not session.state.jobs
    srv.jobs = [info]  # the restarted server still lists the dead job as running
    await session.resync()
    assert not session.state.jobs and not session.idle  # ignored; the revival keeps the tree busy
    server.healthy.set()
    await session._notify()
    await until(lambda: srv.posts("/api/session/ses_kid/prompt"))
    assert srv.posts("/api/session/ses_kid/prompt")[-1]["resume"] is True
    assert not srv.posts("/api/session/ses_kid/model")  # same model after a crash
