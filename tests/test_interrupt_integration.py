"""Interrupt against a real opencode server (ChatGPT login; mind the quota)."""
import asyncio
import time

import pytest

from opencode_client import RunError

pytestmark = pytest.mark.integration

LONG_SHELL = "Use your shell tool to run exactly `sleep 120; echo done`, then reply with its output."


async def shell_running(session, timeout=60):
    """Wait until the session's shell tool call is running."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(r["kind"] == "event" and r["event"]["type"] == "session.tool.progress" for r in session.log.read()):
            return
        await asyncio.sleep(0.5)
    raise AssertionError("shell tool never started")


async def test_interrupt_kills_a_long_tool_and_keeps_the_session(server):
    session = await server.session()
    run = asyncio.create_task(session.prompt(LONG_SHELL))
    await shell_running(session)
    start = time.monotonic()
    assert await session.interrupt() is True
    assert time.monotonic() - start < 15 and session.idle
    with pytest.raises(RunError) as err:
        await run
    assert err.value.error["type"] == "session.interrupted"
    turn = await session.prompt("Reply with just the word OK.", timeout=120)
    assert "OK" in turn.text


async def test_interrupt_cancels_a_background_subagent(server):
    session = await server.session()
    await session.prompt("Start a background subagent (general agent) that runs exactly `sleep 120; echo built` with "
                         "the shell tool. Then just say you started it.", until="session", timeout=120)
    assert session.background_jobs()
    assert await asyncio.wait_for(session.interrupt(), 60) is True
    assert session.idle and not session.background_jobs()
    returned_at = len(session.log.read())
    await asyncio.sleep(5)  # the cancelled subagent's result reaches the parent after the cancel
    later = [r["event"]["type"] for r in session.log.read()[returned_at:]
             if r["kind"] == "event" and r["event"]["data"].get("sessionID") == session.id]
    assert "session.execution.started" not in later  # the parent did not wake up after "stopped"
    assert session.idle
    turn = await session.prompt("Reply with just the word OK.", timeout=120)  # usable: not busy
    assert "OK" in turn.text


async def test_inject_interrupt_redirects_mid_tool(server):
    session = await server.session()
    run = asyncio.create_task(session.prompt(LONG_SHELL))
    await shell_running(session)
    await session.inject("Stop that command. Do not run it again. Reply with exactly: REDIRECTED", interrupt=True)
    turn = await asyncio.wait_for(run, 90)  # the run continues with the redirect: no RunError
    assert "REDIRECTED" in turn.text


async def test_prompt_interrupt_on_timeout_leaves_session_usable(server):
    session = await server.session()
    with pytest.raises(TimeoutError):
        await session.prompt(LONG_SHELL, timeout=15, interrupt_on_timeout=True)
    assert session.idle
    turn = await session.prompt("Reply with just the word OK.", timeout=120)
    assert "OK" in turn.text
