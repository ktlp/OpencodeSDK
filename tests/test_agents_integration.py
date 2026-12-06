"""Live: agents from opencode.json, per-folder write permissions, subagent logging and steering."""
import asyncio

import pytest

from opencode_client import Agent, OpencodeServer, may_launch, write_config, write_only_in

from .conftest import TEST_MODEL

pytestmark = pytest.mark.integration


@pytest.fixture
async def team_server(tmp_path):
    work = tmp_path / "work"
    (work / "out").mkdir(parents=True)
    (work / "data.txt").write_text("the answer is 42\n")
    write_config(work, [
        Agent("lead", "Delegates to the helper", mode="primary", model=TEST_MODEL,
              permissions=write_only_in("out") + may_launch("helper")),
        Agent("helper", "Does small file tasks", model=TEST_MODEL, permissions=write_only_in("out"),
              prompt="Do exactly what you are asked with your tools, then report in one sentence."),
    ])
    srv = await OpencodeServer.start(directory=work, log_dir=tmp_path / "logs")
    try:
        yield srv, work
    finally:
        await srv.close()


async def test_writes_outside_the_folder_are_denied_and_subagent_round_is_logged(team_server):
    server, work = team_server
    session = await server.session(agent="lead")
    turn = await session.prompt(
        "Launch the helper subagent with this task: read data.txt, write its content to out/copy.txt, then try "
        "to write `x` to root.txt and report whether each write worked. Relay its report.", timeout=300)
    assert (work / "out" / "copy.txt").exists()
    assert not (work / "root.txt").exists()
    failed = [r for r in session.log.read() if r["kind"] == "event" and r["event"]["type"] == "session.tool.failed"]
    assert any((r["event"]["data"].get("error") or {}).get("type") == "permission.rejected" for r in failed)
    sub = next(s for s in turn.subagents if s["agent"] == "helper")
    assert sub["child"] != session.id and sub["tool_calls"]
    assert [r for r in session.log.read() if r["kind"] == "subagent.turn"]


async def test_steer_a_running_subagent_directly(team_server):
    server, _ = team_server
    steered = asyncio.Event()

    async def on_background(job: dict) -> None:
        if steered.is_set():
            return
        steered.set()
        child = await session.subagent(job)
        await asyncio.sleep(3)
        await child.inject("SUPERVISOR: stop after the first command and end your report with the word BANANA.")

    session = await server.session(agent="lead", on_background=on_background)
    turn = await session.prompt(
        "Launch the helper subagent with this task: run `sleep 4; echo one`, then `sleep 4; echo two`, then "
        "`sleep 4; echo three` with the shell tool, one call each, and report the outputs. A supervisor may "
        "steer the helper directly; that is expected. Relay its report word for word.", timeout=300)
    assert steered.is_set()
    assert any("BANANA" in (s.get("text") or "") for s in turn.subagents) or "BANANA" in turn.text
