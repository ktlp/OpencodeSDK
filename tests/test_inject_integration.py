import asyncio

import pytest

pytestmark = pytest.mark.integration

STEER_PROMPT = ("Use your shell tool to run these commands one at a time, in separate tool calls: "
                "`sleep 4; echo step1`, then `sleep 4; echo step2`, then `sleep 4; echo step3`.")
BG_PROMPT = ("Start a background subagent (general agent, run it in the background) whose task is: "
             "'run `sleep 20; echo bg-done` with the shell tool and report the output'. "
             "While it runs, do not wait idly: tell me you started it.")


def events(session, type_):
    return [r for r in session.log.read() if r["kind"] == "event" and r["event"]["type"] == type_]


async def wait_for_event(session, type_, timeout=90):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not events(session, type_):
        assert loop.time() < end, f"no {type_} event within {timeout}s"
        await asyncio.sleep(0.2)


async def test_inject_mid_tool_reaches_model_before_next_action(server):
    session = await server.session()
    await session.prompt(STEER_PROMPT, wait=False)
    await wait_for_event(session, "session.tool.called")
    mid = await session.inject("STOP. Do not run any more commands. Reply with exactly the word BANANA.")
    await session.wait_idle(timeout=120)

    last = next(m for m in await session.messages() if m["type"] == "assistant")
    assert "BANANA" in " ".join(c.get("text", "") for c in last["content"] if c["type"] == "text")
    records = session.log.read()
    [delivered] = [i for i, r in enumerate(records) if r["kind"] == "inject.delivered" and r["id"] == mid]
    # no new action after the model received it (some models send all three calls in one step, before it)
    assert not [r for r in records[delivered:]
                if r["kind"] == "event" and r["event"]["type"] == "session.tool.called"]


async def test_prompt_waits_for_background_and_inject_lands_in_parent(server):
    holder = {}

    async def on_background(job):
        # the job starts while the parent is still finishing its step; wait for the idle window
        await holder["session"].wait_idle(timeout=120, until="session")
        holder["inject"] = await holder["session"].inject(
            "The secret word is KIWI. When you report the background result, include the secret word.")

    session = await server.session(on_background=on_background)
    holder["session"] = session
    turn = await asyncio.wait_for(session.prompt(BG_PROMPT), 240)

    assert "bg-done" in turn.text and "KIWI" in turn.text
    records = session.log.read()
    kinds = [r["kind"] for r in records]
    assert kinds.index("background.started") < kinds.index("background.ended")
    first_end = next(i for i, r in enumerate(records) if r["kind"] == "event"
                     and r["event"]["type"] == "session.execution.succeeded"
                     and r["event"]["data"]["sessionID"] == session.id)
    delivered = next(i for i, r in enumerate(records) if r["kind"] == "inject.delivered"
                     and r["id"] == holder["inject"])
    assert delivered > first_end
