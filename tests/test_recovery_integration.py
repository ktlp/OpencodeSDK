"""Live: a run survives `opencode serve` being killed in the middle of it."""
import asyncio
import os
import signal

import pytest

from opencode_client import Resilience

pytestmark = pytest.mark.integration


async def test_run_continues_after_the_server_is_killed(server):
    session = await server.session(resilience=Resilience(backoff=1, stall_timeout=120))
    run = asyncio.create_task(session.prompt(
        "Run `sleep 8; echo first` with your shell tool, then run `echo second`, then reply with both outputs.",
        timeout=400))
    loop = asyncio.get_running_loop()
    end = loop.time() + 120
    while not any(r["kind"] == "event" and r["event"]["type"] == "session.tool.called" for r in session.log.read()):
        assert loop.time() < end, "the shell tool never started"
        await asyncio.sleep(0.2)
    os.kill(server.proc.pid, signal.SIGKILL)
    turn = await run
    assert server.restarts == 1
    assert "second" in turn.text
    kinds = [r["kind"] for r in session.log.read()]
    assert "server.exited" in kinds and "recover" in kinds
