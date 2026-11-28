import pytest

from opencode_client import AutoContinue, FileExists

pytestmark = pytest.mark.integration


async def test_auto_continue_until_done_file_exists(server, tmp_path):
    session = await server.session(auto_continue=AutoContinue(
        FileExists("DONE"),
        message="Continue: now create an empty file named DONE in the current directory with your shell tool."))
    turn = await session.prompt(
        "Create a file named step1.txt containing 'one' with your shell tool. Then stop and reply "
        "'waiting for confirmation'. Do not create any other files.")
    assert (tmp_path / "DONE").exists() and (tmp_path / "step1.txt").exists()
    assert turn.completed is True
    rounds = [r for r in session.log.read() if r["kind"] == "auto_continue"]
    assert 1 <= len(rounds) <= 3
