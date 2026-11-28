import asyncio
from types import SimpleNamespace

import pytest

from opencode_client.autocontinue import AutoContinue, FileExists
from opencode_client.session import RunError

from .fakes import SID, ev, feed, make_session, run_events, until

PROMPT = f"/api/session/{SID}/prompt"
DEFAULT = "Continue. The task is not finished yet."


def answers(*values):
    it = iter(values)
    calls = []

    def condition(session):
        calls.append(1)
        return next(it)

    condition.calls = calls
    return condition


async def finish_round(srv, session, n):
    """Wait for the n-th prompt POST, then play a successful run for it."""
    await until(lambda: len(srv.posts(PROMPT)) >= n)
    await feed(session, *run_events(srv.posts(PROMPT)[n - 1]["id"]))


async def test_continues_until_condition_met(tmp_path):
    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(answers(False, False, True)))
    task = asyncio.create_task(session.prompt("work"))
    for n in (1, 2, 3):
        await finish_round(srv, session, n)
    turn = await asyncio.wait_for(task, 2)
    texts = [b["text"] for b in srv.posts(PROMPT)]
    assert texts == ["work", DEFAULT, DEFAULT] and turn.completed is True
    rounds = [r for r in session.log.read() if r["kind"] == "auto_continue"]
    assert [r["attempt"] for r in rounds] == [1, 2] and rounds[0]["message"] == DEFAULT


async def test_exhausted_returns_incomplete_turn(tmp_path):
    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(lambda s: False, max_attempts=2))
    task = asyncio.create_task(session.prompt("work"))
    for n in (1, 2, 3):
        await finish_round(srv, session, n)
    turn = await asyncio.wait_for(task, 2)
    assert turn.completed is False and len(srv.posts(PROMPT)) == 3


async def test_attempts_reset_on_each_prompt(tmp_path):
    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(answers(False, True, False, True),
                                                                        max_attempts=1))
    for first in (1, 3):
        task = asyncio.create_task(session.prompt("work"))
        await finish_round(srv, session, first)
        await finish_round(srv, session, first + 1)
        assert (await asyncio.wait_for(task, 2)).completed is True


async def test_no_continue_after_failure(tmp_path):
    condition = answers(False)
    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(condition))
    task = asyncio.create_task(session.prompt("work"))
    await until(lambda: srv.posts(PROMPT))
    await feed(session, ev("session.execution.started"), ev("session.execution.failed", error={"type": "x"}))
    with pytest.raises(RunError):
        await asyncio.wait_for(task, 2)
    assert condition.calls == [] and "auto_continue" not in [r["kind"] for r in session.log.read()]


async def test_condition_error_propagates(tmp_path):
    def broken(session):
        raise KeyError("oops")

    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(broken))
    task = asyncio.create_task(session.prompt("work"))
    await finish_round(srv, session, 1)
    with pytest.raises(KeyError):
        await asyncio.wait_for(task, 2)
    assert "auto_continue.error" in [r["kind"] for r in session.log.read()]


async def test_async_condition(tmp_path):
    async def done(session):
        return True

    srv, _, session = make_session(tmp_path, auto_continue=AutoContinue(done))
    task = asyncio.create_task(session.prompt("work"))
    await finish_round(srv, session, 1)
    assert (await asyncio.wait_for(task, 2)).completed is True


def test_file_exists_relative_to_server_directory(tmp_path):
    stub = SimpleNamespace(server=SimpleNamespace(directory=tmp_path))
    check = FileExists("DONE")
    assert check(stub) is False
    (tmp_path / "DONE").touch()
    assert check(stub) is True
    assert FileExists(tmp_path / "DONE")(SimpleNamespace(server=SimpleNamespace(directory=None))) is True


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        AutoContinue(lambda s: True, max_attempts=0)
