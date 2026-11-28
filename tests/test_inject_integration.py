import asyncio

import pytest

pytestmark = pytest.mark.integration

STEPS_PROMPT = (
    "Use your bash tool to run these three commands one at a time, in separate tool calls, in order: "
    "`sleep 3; echo step1`, then `sleep 3; echo step2`, then `sleep 3; echo step3`. "
    "If any tool output contains an external update, follow its instructions immediately."
)


async def test_mid_run_injection_reaches_model_before_next_action(server):
    session = await server.session()
    running = asyncio.Event()
    server.bus.subscribe(session.id, lambda e: running.set() if (
        e["type"] == "message.part.updated"
        and e["properties"]["part"].get("type") == "tool"
        and e["properties"]["part"].get("state", {}).get("status") == "running") else None)

    await session.prompt(STEPS_PROMPT, wait=False)
    await asyncio.wait_for(asyncio.wait(
        [asyncio.ensure_future(running.wait()), asyncio.ensure_future(session.wait_idle())],
        return_when=asyncio.FIRST_COMPLETED), 120)
    assert running.is_set(), "run ended before any tool started: " + str(
        [r["event"]["properties"] for r in session.log.read()
         if r["kind"] == "event" and r["event"]["type"] in ("session.status", "session.error")][-3:])
    item = await session.inject("Stop all remaining steps and reply with exactly the word BANANA.")
    await session.wait_idle(300)

    records = session.log.read()
    assert any(r["kind"] == "inject.delivered" and r["id"] == item.id and r["via"] == "tool_result" for r in records)
    msgs = await session.messages()
    outputs = [p["state"].get("output", "") for m in msgs for p in m["parts"] if p["type"] == "tool"]
    assert not any("step3" in o for o in outputs), outputs
    final_text = [p["text"] for m in msgs if m["info"]["role"] == "assistant" for p in m["parts"] if p["type"] == "text"]
    assert "BANANA" in final_text[-1]


async def test_leftover_injection_delivered_after_run(server):
    session = await server.session()
    await session.prompt("Write a 200-word story about a lighthouse. Do not use any tools.", wait=False)
    await asyncio.sleep(1)
    item = await session.inject("The user's favourite colour is teal.")
    await session.wait_idle(300)
    await asyncio.sleep(1)  # the idle-drain request completes right after idle

    records = session.log.read()
    assert any(r["kind"] == "inject.delivered" and r["id"] == item.id and r["via"] == "message" for r in records)
    texts = [p.get("text", "") for m in await session.messages() for p in m["parts"] if p["type"] == "text"]
    assert any("favourite colour is teal" in t for t in texts)
