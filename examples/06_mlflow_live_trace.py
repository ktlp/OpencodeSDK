"""A long agent run (several minutes) to watch live in MLflow.

    MLFLOW_TRACKING_URI=http://localhost:5000 uv run python examples/06_mlflow_live_trace.py

One prompt coordinates a small build in a fresh temp directory and exercises everything the
tracer records:
- shell tool calls, with sleeps so steps appear one by one in the MLflow UI;
- three background subagents working in parallel, one of which starts its own subagent
  (nesting is enabled with `experimental.subagent_depth: 2` in the workdir's opencode.json);
- outside information injected mid-run, and again while the subagents work, which makes the
  model send them follow-up rounds;
- an auto-continue round (the prompt says not to write REPORT.md; the condition requires it);
- a fork and a compaction afterwards, each its own trace.

Open the printed experiment link and refresh: the run's trace is IN_PROGRESS while it works.
Start MLflow first: `docker compose -f infra/mlflow/docker-compose.yml up -d` (see README).
"""
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

from opencode_client import AutoContinue, FileExists, MlflowTracer, OpencodeServer

MODEL = os.environ.get("OPENCODE_MODEL", "opencode-go/glm-5.4#low")
URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

TASK = """You are coordinating a small build in this directory. Work like this:
1. Use your shell tool to run `sleep 5; mkdir -p pkg tests; echo ready`.
2. Start THREE background subagents (general agent) at the same time, one per module:
   - `pkg/stats.py` with mean, median and stdev (only the math module) and `tests/test_stats.py`;
   - `pkg/text.py` with slugify, word_count and title_case, and `tests/test_text.py`;
   - `pkg/dates.py` with is_leap_year, days_in_month and day_of_year, and `tests/test_dates.py`.
   Tell each subagent to: first run `sleep 8` with the shell tool; write its module, and tests as
   plain functions named test_* that use assert; run them with `python -m pytest -q <test file>`, or
   if pytest is missing, by importing the test file and calling each test_* function in a
   `python -c` command; fix until they pass; then report the result.
   Tell the dates subagent to start its own subagent to write `tests/test_dates.py` for it.
3. Then briefly tell me what you launched and end your response.
4. When all three have reported back, run all the tests once with the shell tool and summarize.
Do not write REPORT.md yet."""

CONTINUE = ("Continue: use your shell tool to write REPORT.md summarizing each module, its functions and "
            "the test results.")
MID_RUN_INFO = "FYI from outside: every function must have type hints. Make sure the subagents know."
BACKGROUND_INFO = ("Outside info while your subagents work: the team decided every module must define "
                   "__all__. Send each subagent a follow-up asking it to add __all__ and re-run its tests.")


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="opencode-trace-demo-"))
    (workdir / "opencode.json").write_text(json.dumps({"experimental": {"subagent_depth": 2}}))
    tracer = MlflowTracer(URI, experiment="opencode-live-demo")
    started = time.monotonic()

    def say(msg: str) -> None:
        print(f"[{time.monotonic() - started:6.1f}s] {msg}", flush=True)

    say(f"watch live: {URI}/#/experiments/{tracer.experiment_id}")
    say(f"workdir: {workdir}")
    async with await OpencodeServer.start(directory=workdir, log_dir=workdir / "logs", model=MODEL,
                                          tracer=tracer) as server:
        sent_background_info = False

        async def on_background(job: dict) -> None:
            nonlocal sent_background_info
            say(f"background job started: {job.get('description') or job.get('kind')}")
            if job.get("sessionID") == session.id and not sent_background_info:
                sent_background_info = True
                await asyncio.sleep(10)  # let the subagents get going
                await session.inject(BACKGROUND_INFO)
                say("injected: __all__ requirement (waits for the parent to wake)")

        session = await server.session(on_background=on_background,
                                       auto_continue=AutoContinue(FileExists("REPORT.md"), message=CONTINUE,
                                                                  max_attempts=2))
        run = asyncio.create_task(session.prompt(TASK, timeout=1800))
        await asyncio.sleep(3)  # the parent is inside its first `sleep 5` shell call
        await session.inject(MID_RUN_INFO)
        say("injected: type hints (lands before the model's next call)")
        turn = await run
        say(f"run finished: completed={turn.completed}, REPORT.md exists={(workdir / 'REPORT.md').exists()}, "
            f"tool calls={len(turn.tool_calls)}, tokens={turn.tokens}")

        branch = await session.fork()
        alt = await branch.prompt("In two sentences: which module was the hardest and why?")
        say(f"fork answered: {alt.text[:150]}")
        summary = await session.compact()
        say(f"compacted ({len(summary)} chars)")
    say(f"done. traces: {URI}/#/experiments/{tracer.experiment_id}")


if __name__ == "__main__":
    asyncio.run(main())
