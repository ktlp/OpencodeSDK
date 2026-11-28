import pytest

from opencode_client.server import OpencodeServer

from .conftest import TEST_MODEL

pytestmark = pytest.mark.integration


async def test_prompt_returns_turn_with_text_and_reasoning(server):
    session = await server.session()
    turn = await session.prompt("Think it through: what is 17 * 23? Reply with only the number.")
    assert "391" in turn.text
    assert turn.reasoning != ""
    assert turn.tokens
    assert session.busy is False


async def test_log_contains_events_and_turn(server):
    session = await server.session()
    await session.prompt("Think it through: what is 17 * 23? Reply with only the number.")
    records = session.log.read()
    assert session.log.path == server.log_dir / f"{session.id}.jsonl"
    reasoning_events = [
        r for r in records
        if r["kind"] == "event"
        and r["event"]["type"] == "message.part.updated"
        and r["event"]["properties"]["part"]["type"] == "reasoning"
    ]
    assert reasoning_events
    assert len([r for r in records if r["kind"] == "turn"]) == 1


async def test_long_run_exceeds_http_timeout(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", http_timeout=2, model=TEST_MODEL)
    try:
        session = await srv.session()
        turn = await session.prompt(
            "Run the shell command `sleep 5; echo done` with your bash tool, then reply with the word finished."
        )
        assert any(c["tool"] == "bash" for c in turn.tool_calls)
    finally:
        await srv.close()


async def test_fork_branches_history(server):
    session = await server.session()
    await session.prompt("Remember the number 41. Reply with only: OK")
    parent_count = len(await session.messages())

    child = await session.fork()
    turn = await child.prompt("What number did I ask you to remember? Reply with only the number.")

    assert "41" in turn.text
    assert len(await session.messages()) == parent_count


async def test_compact_emits_compacted_and_keeps_facts(server):
    session = await server.session()
    await session.prompt("Remember the number 41. Reply with only: OK")
    await session.prompt("Name a colour. Reply with one word.")
    await session.compact()

    assert any(r["kind"] == "compact" for r in session.log.read())
    turn = await session.prompt("What number did I ask you to remember? Reply with only the number.")
    assert "41" in turn.text
