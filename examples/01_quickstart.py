"""Quickstart: prompt, see the model's thinking, steer it mid-run, read the log.

    uv run python examples/01_quickstart.py

Starts its own `opencode serve` in a fresh temp directory and logs every event (thinking
included) to <tmp>/logs/<session id>.jsonl. Read that log with:

    uv run python -m opencode_client.logview <tmp>/logs/<session id>.jsonl
"""
import asyncio

from _common import MODEL, THINKING_MODEL, say, tracer_from_env, workspace

from opencode_client import OpencodeServer
from opencode_client.logview import load, summary_lines


async def main() -> None:
    work, logs = workspace("quickstart")
    async with await OpencodeServer.start(directory=work, log_dir=logs, model=MODEL,
                                          tracer=tracer_from_env()) as server:
        session = await server.session()

        # 1. A prompt that makes the model think. turn.reasoning is its thinking text,
        #    turn.tokens["reasoning"] the thinking tokens.
        turn = await session.prompt("How many positive integers below 1000 are divisible by 6 or 15 "
                                    "but not by 10? Reason carefully, then give just the number.",
                                    model=THINKING_MODEL)
        say("answer:  ", turn.text)
        say("thinking:", turn.reasoning[:300] or "(this model/effort exposed none)")
        say("tokens:  ", turn.tokens)

        # 2. Steer a running agent: the text lands after its current tool call, before its next step.
        run = asyncio.create_task(session.prompt(
            "Use your shell tool to run `sleep 3; echo a`, then `sleep 3; echo b`, then `sleep 3; echo c`, "
            "one per tool call, then list the letters you printed.", model=MODEL))
        await asyncio.sleep(4)
        await session.inject("Change of plan: skip the remaining commands and just say which letters you printed.")
        turn = await run
        say("after steering:", turn.text)

        # 3. Everything is in the log: one file per session tree (subagents included).
        log = session.log.path
    say("log:", log)
    for line in summary_lines(load(log), log):
        print("   ", line)
    print(f"\n    uv run python -m opencode_client.logview {log}")


if __name__ == "__main__":
    asyncio.run(main())
