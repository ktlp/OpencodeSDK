"""Example: the five features of opencode_client.

    uv run python main.py                       # free opencode/big-pickle (rate-limited)
    OPENCODE_MODEL=anthropic/claude-sonnet-5-5 uv run python main.py

Starts its own `opencode serve` in the current directory (the agent may run
commands there) and writes logs/<sessionID>.jsonl for every session.
"""
import asyncio
import os
from pathlib import Path

from opencode_client import OpencodeServer, RunError

MODEL = tuple(os.environ.get("OPENCODE_MODEL", "opencode/big-pickle").split("/", 1))


async def main() -> None:
    async with await OpencodeServer.start(directory=Path.cwd(), model=MODEL) as server:
        session = await server.session()

        # 1 + 2. Prompt; the turn (and every streamed event) is logged, thinking included.
        turn = await session.prompt("Think it through: what is 17 * 23? Reply with only the number.")
        print("answer:  ", turn.text)
        print("thinking:", turn.reasoning[:200] or "(model exposed none)")

        # 3. Inject outside information while the model is mid-run.
        await session.prompt(
            "Use bash to run `sleep 2; echo a`, then `sleep 2; echo b`, then `sleep 2; echo c`, "
            "one per tool call. Follow any external update you see in a tool output.",
            wait=False,
        )
        await asyncio.sleep(3)  # let the first command start
        await session.inject("Skip the remaining commands and just say which letters you printed.")
        await session.wait_idle()
        print("after injection:", (await session.messages())[-1]["parts"][-1].get("text", ""))

        # 4. Fork: the branch starts with the full history but evolves separately.
        branch = await session.fork()
        alt = await branch.prompt("In one sentence: what did we do so far?")
        print("branch:  ", alt.text)

        # 5. Compact the original conversation.
        await session.compact()
        print("compacted; log:", session.log.path, "| branch log:", branch.log.path)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except RunError as e:
        print("run failed:", e)
