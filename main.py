"""Example: the seven features of opencode_client on OpenCode 2.

    uv run python main.py
    OPENCODE_MODEL=anthropic/claude-sonnet-5-5 uv run python main.py
    MLFLOW_TRACKING_URI=http://localhost:5000 uv run python main.py   # also trace live to MLflow

Starts its own `opencode serve` in a fresh temporary directory (the agent runs commands
there, never in this repo) and writes <tmp>/logs/<sessionID>.jsonl for every session.
"""
import asyncio
import os
import tempfile
from pathlib import Path

from opencode_client import AutoContinue, FileExists, MlflowTracer, OpencodeServer, RunError

MODEL = os.environ.get("OPENCODE_MODEL", "openai/gpt-6.2-astra-fast")
REASONING_MODEL = os.environ.get("OPENCODE_REASONING_MODEL", "openai/gpt-6.2-sol#high")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI")  # set it to trace every run live in MLflow


def last_text(messages: list[dict]) -> str:
    latest = next(m for m in messages if m["type"] == "assistant")  # newest first
    return " ".join(c.get("text", "") for c in latest["content"] if c["type"] == "text")


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="opencode-demo-"))
    tracer = MlflowTracer(MLFLOW_URI, experiment="opencode-demo") if MLFLOW_URI else None
    async with await OpencodeServer.start(directory=workdir, log_dir=workdir / "logs", model=MODEL,
                                          tracer=tracer) as server:
        session = await server.session()

        # 1 + 2. Prompt; the turn and every streamed event are logged, thinking included.
        turn = await session.prompt(
            "In three sentences: how does Raft's leader election differ from Multi-Paxos? "
            "Reason carefully about the subtle points first.",
            model=REASONING_MODEL,
        )
        print("answer:  ", turn.text[:200])
        print("thinking:", turn.reasoning[:200] or "(model exposed none)")

        # 3. Inject outside information while the model is mid-run: it lands before its next action.
        await session.prompt(
            "Use your shell tool to run `sleep 3; echo a`, then `sleep 3; echo b`, then `sleep 3; echo c`, "
            "one per tool call.",
            model=MODEL, wait=False,
        )
        await asyncio.sleep(4)
        await session.inject("Skip the remaining commands and just say which letters you printed.")
        await session.wait_idle()
        print("after injection:", last_text(await session.messages()))

        # 7. Background agents: use the time the subagent works to pass information to the parent.
        async def on_background(job: dict) -> None:
            await bg.wait_idle(until="session")  # the parent is idle, waiting for the result
            await bg.inject("FYI from outside: the deploy window opens at 15:00. Mention it in your report.")

        bg = await server.session(on_background=on_background)
        report = await bg.prompt(
            "Start a background subagent (general agent, in the background) to run `sleep 10; echo built` "
            "with the shell tool and report the output. Tell me you started it, then report when it is done."
        )
        print("background report:", report.text[-300:])

        # 6. Auto-continue until a condition holds (here: a DONE file exists).
        worker = await server.session(auto_continue=AutoContinue(
            FileExists("DONE"),
            message="Continue: create an empty file named DONE with your shell tool."))
        result = await worker.prompt("Create notes.txt containing 'hello' with your shell tool, then stop.")
        print(f"auto-continue: done={(workdir / 'DONE').exists()} completed={result.completed}")

        # 4. Fork: the branch starts with the full history but evolves separately.
        branch = await session.fork()
        alt = await branch.prompt("In one sentence: what did we do so far?")
        print("branch:  ", alt.text)

        # 5. Compact the original conversation.
        summary = await session.compact()
        print("compacted:", summary[:200])
        print("logs in", workdir / "logs")
    if tracer is not None:
        print(f"traces: {MLFLOW_URI}/#/experiments/{tracer.experiment_id}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except RunError as e:
        print("run failed:", e)
        raise SystemExit(1)
