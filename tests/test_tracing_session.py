"""Sessions of a server with a tracer feed their records to a TraceBuilder (fake backend)."""
import asyncio
import time

from opencode_client.session import Session

from .fakes import ASSISTANT, SID, FakeBackend, feed, kinds, make_session, run_events, start_prompt


async def test_traced_prompt_produces_a_finished_trace(tmp_path):
    fb = FakeBackend()
    srv, _, session = make_session(tmp_path, tracer=fb)
    task, mid = await start_prompt(srv, session, "hi")
    srv.messages = [ASSISTANT("msg_a", "hello")]
    await feed(session, *run_events(mid))
    await asyncio.wait_for(task, 2)
    [run] = fb.named("prompt")
    assert run["end"] and run["outputs"]["text"] == "hello" and run["inputs"] == {"text": "hi"}


async def test_backend_failure_does_not_break_prompt(tmp_path):
    class Boom(FakeBackend):
        def start_span(self, *a, **k):
            raise ConnectionError("mlflow down")

    srv, _, session = make_session(tmp_path, tracer=Boom())
    task, mid = await start_prompt(srv, session)
    await feed(session, *run_events(mid))
    assert (await asyncio.wait_for(task, 2)).completed
    assert "tracer.error" in kinds(session)


async def test_two_sessions_trace_separately(tmp_path):
    fb = FakeBackend()
    _, server, first = make_session(tmp_path, tracer=fb)
    second = Session(server, "ses_two")
    for s in (first, second):
        s.log.write("run.started", origin="prompt", id="m", text="x")
        s.log.write("turn", text="y", completed=True)
    runs = fb.named("prompt")
    assert {r["metadata"]["mlflow.trace.session"] for r in runs} == {SID, "ses_two"}
    assert all(r["end"] for r in runs)


async def test_close_flushes_tracer(tmp_path):
    fb = FakeBackend()
    _, server, _ = make_session(tmp_path, tracer=fb)
    await server.close()
    assert fb.flushed == 1


def test_untraced_session_has_no_tracer(tmp_path):
    _, _, session = make_session(tmp_path)
    assert session.tracer is None


async def test_close_does_not_wait_long_for_a_stuck_flush(tmp_path):
    class Stuck(FakeBackend):
        def flush(self):
            time.sleep(2)

    _, server, _ = make_session(tmp_path, tracer=Stuck())
    server.flush_timeout = 0.2
    loop = asyncio.get_running_loop()
    start = loop.time()
    await server.close()
    assert loop.time() - start < 1
