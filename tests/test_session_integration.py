import pytest

from opencode_client.server import OpencodeServer

from .conftest import REASONING_MODEL, TEST_MODEL

pytestmark = pytest.mark.integration

REASONING_PROMPT = ("Explain the difference between a monad and an applicative functor, and between Raft and "
                    "Paxos leader election. Reason carefully about the subtle points before answering; "
                    "a thorough answer is welcome.")


async def test_prompt_returns_text(server):
    session = await server.session()
    turn = await session.prompt("What is 17 * 23? Reply with only the number.")
    assert "391" in turn.text and turn.tokens["output"] > 0 and session.idle


async def test_reasoning_is_returned_and_logged(server):
    session = await server.session()
    turn = await session.prompt(REASONING_PROMPT, model=REASONING_MODEL)
    assert turn.tokens["reasoning"] > 0 and turn.reasoning != ""
    kinds = [r["event"]["type"] for r in session.log.read() if r["kind"] == "event"]
    assert any(k.startswith("session.reasoning.") for k in kinds)


async def test_long_run_exceeds_http_timeout(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", http_timeout=2, model=TEST_MODEL)
    try:
        session = await srv.session()
        turn = await session.prompt("Run `sleep 5; echo done` with your shell tool, then reply finished.")
        assert any(c["name"] == "shell" for c in turn.tool_calls)
        assert (tmp_path / "logs" / "opencode-server.log").stat().st_size > 0
    finally:
        await srv.close()
