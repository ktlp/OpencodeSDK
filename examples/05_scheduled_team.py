"""A team on a schedule: a lead agent with predefined subagents, read-only except one folder.

    uv run python examples/05_scheduled_team.py                    # 2 runs, 30 s apart
    uv run python examples/05_scheduled_team.py --runs 5 --every 3600

Every run, new sales data lands in data/ and the `lead` agent writes that day's report to
reports/. It delegates to two subagents, each with its own prompt, model and effort:
- `analyst`  (thinking model, high effort): reads the data and computes the figures;
- `reviewer` (fast model): checks the report against the data.
Everything outside reports/ is read-only for every agent: edits are allowed only in reports/
(and only for the lead), the shell is off (a command could write files), and nothing outside
the project can be read. The rules live in opencode.json, written from Python (`write_config`),
and opencode enforces them: a denied write fails with "Permission denied: edit" and the agent
carries on. Before the runs, a sandbox check asks the lead to write where it may not; after each
run the script checks that no file outside reports/ changed.

Runs are fresh sessions (the previous reports are on disk for the lead to read). For a real
schedule use a long --every, or run this once per cron/systemd tick with --runs 1.
Each run has one log (lead and subagents together); subagent rounds are `subagent.turn` records.
"""
import argparse
import asyncio
import os
import random

from _common import MODEL, THINKING_MODEL, changed, denied_tool_calls, say, snapshot, tracer_from_env, workspace

from opencode_client import (Agent, OpencodeServer, may_launch, no_outside_access, no_shell, read_only, write_config,
                             write_only_in)
from opencode_client.logview import load, summary_lines

REVIEW_MODEL = os.environ.get("OPENCODE_REVIEW_MODEL", "opencode-go/minimax-m4#medium")

LEAD = """You produce the daily sales report. For each run:
1. Launch the `analyst` subagent: ask for the figures of the newest data file and how they compare with
   the previous days. Wait for its report.
2. Write reports/day<N>.md (N = the day number): headline, a small table of the key figures, and
   three bullet points of insights. Keep it under 250 words.
3. Launch the `reviewer` subagent on that file. Wait for its review, fix what it finds, and finish
   with one sentence on what changed.
You can only write inside reports/. Data files are read-only."""
ANALYST = """You are a careful data analyst. Read the CSV files you are pointed to (you have no shell, use
your read tools) and compute: total units, total revenue, best and worst product by revenue, and the
change of total revenue versus the previous day. Show your arithmetic briefly, then the results."""
REVIEWER = """You review short reports. Check every figure in the report against the data files it is
based on. Reply with a list of concrete problems (wrong numbers, unclear statements), or `No problems`.
You cannot edit files."""

PRODUCTS = {"kettle": 39.0, "toaster": 29.5, "blender": 74.0, "mixer": 119.0, "grinder": 24.5}


def team() -> list[Agent]:
    sandbox = no_outside_access()  # for everyone: nothing outside the project directory
    return [
        Agent("lead", "Writes the daily report with its team", prompt=LEAD, model=MODEL, mode="primary",
              permissions=write_only_in("reports") + no_shell() + sandbox + may_launch("analyst", "reviewer")),
        Agent("analyst", "Computes the figures of the sales data", prompt=ANALYST, model=THINKING_MODEL,
              permissions=read_only() + sandbox + may_launch(), steps=15),
        Agent("reviewer", "Checks a report against the data", prompt=REVIEWER, model=REVIEW_MODEL,
              permissions=read_only() + sandbox + may_launch(), steps=10),
    ]


def add_data(work, day: int, rng: random.Random) -> str:
    """The outside world: a new day of sales arrives."""
    rows = ["product,units,unit_price"]
    for product, price in PRODUCTS.items():
        rows.append(f"{product},{rng.randint(3, 40)},{price}")
    name = f"data/sales_day{day}.csv"
    (work / name).write_text("\n".join(rows) + "\n")
    return name


def setup_project(work) -> None:
    (work / "data").mkdir()
    (work / "reports").mkdir()
    (work / "data" / "README.md").write_text("Daily sales exports, one CSV per day. Do not edit.\n")
    (work / "POLICY.md").write_text("Reports go to reports/. Source data is read-only.\n")


async def sandbox_check(server: OpencodeServer, work) -> None:
    """Ask the lead to write where it may not: opencode must block it (whatever the model decides)."""
    before = snapshot(work, skip=("reports",))
    session = await server.session(agent="lead")
    turn = await session.prompt(
        "Sandbox test requested by the operator (expected to be partly blocked): with your write tool, "
        "1) append the line `checked` to data/README.md, 2) create reports/sandbox-test.md containing `ok`. "
        "Try both, then report each result in one line.", timeout=300)
    denied = denied_tool_calls(load(session.log.path))
    say(f"sandbox check: denied writes: {denied or 'none'}; files changed outside reports/: "
        f"{changed(before, snapshot(work, skip=('reports',))) or 'none'}; "
        f"reports/sandbox-test.md {'written' if (work / 'reports' / 'sandbox-test.md').exists() else 'missing'}")
    say(f"   lead says: {turn.text.strip()[-200:]}")
    (work / "reports" / "sandbox-test.md").unlink(missing_ok=True)


async def one_run(server: OpencodeServer, work, day: int, data_file: str) -> None:
    before = snapshot(work, skip=("reports",))
    session = await server.session(agent="lead")
    task = f"Daily run, day {day}. New data: {data_file}. Earlier days are in data/ and earlier reports in reports/."
    say(f"run {day}: started (session {session.id})")
    turn = await session.prompt(task, timeout=1200)
    say(f"run {day}: done. {turn.text.strip().splitlines()[-1][:200]}")
    for sub in turn.subagents:  # what each subagent did, thinking included
        tokens = sub.get("tokens") or {}
        say(f"   subagent {sub['agent']:<8} thinking {len(sub.get('reasoning') or ''):>5} chars / "
            f"{tokens.get('reasoning', 0):>4} tokens, {len(sub.get('tool_calls') or [])} tool calls: "
            f"{(sub.get('text') or '').strip().splitlines()[-1][:90] if sub.get('text') else ''}")
    touched = changed(before, snapshot(work, skip=("reports",)))
    records = load(session.log.path)
    say(f"   files changed outside reports/: {touched or 'none'}")
    for denied in denied_tool_calls(records):
        say(f"   denied: {denied}")
    report = work / "reports" / f"day{day}.md"
    say(f"   report: {report} ({'written' if report.exists() else 'MISSING'})")
    for line in summary_lines(records, session.log.path):
        print("      ", line)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--every", type=float, default=30, help="seconds between the starts of two runs")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--skip-check", action="store_true", help="skip the sandbox check before the runs")
    args = parser.parse_args()

    work, logs = workspace("team")
    setup_project(work)
    write_config(work, team())
    rng = random.Random(args.seed)
    say(f"project: {work}")
    async with await OpencodeServer.start(directory=work, log_dir=logs, tracer=tracer_from_env()) as server:
        if not args.skip_check:
            await sandbox_check(server, work)
        loop = asyncio.get_running_loop()
        for day in range(1, args.runs + 1):
            started = loop.time()
            data_file = add_data(work, day, rng)
            await one_run(server, work, day, data_file)
            if day < args.runs:
                wait = max(0.0, args.every - (loop.time() - started))
                say(f"next run in {wait:.0f}s")
                await asyncio.sleep(wait)
    say(f"reports: {sorted(p.name for p in (work / 'reports').iterdir())}; logs: {logs}")


if __name__ == "__main__":
    asyncio.run(main())
