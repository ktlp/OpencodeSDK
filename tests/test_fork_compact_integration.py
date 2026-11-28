import pytest

pytestmark = pytest.mark.integration


async def test_fork_branches_history(server):
    session = await server.session()
    await session.prompt("Remember the number 41. Reply with only: OK")
    parent_count = len(await session.messages())

    child = await session.fork()
    turn = await child.prompt("What number did I ask you to remember? Reply with only the number.")

    assert "41" in turn.text
    assert len(await session.messages()) == parent_count


async def test_compact_keeps_facts(server):
    session = await server.session()
    await session.prompt("Remember the number 41. Reply with only: OK")
    await session.prompt("Name a colour. Reply with one word.")
    text = await session.compact()

    assert text.strip()
    assert any(r["kind"] == "compact" for r in session.log.read())
    turn = await session.prompt("What number did I ask you to remember? Reply with only the number.")
    assert "41" in turn.text
