"""Steering: an agent works on its own; a supervisor (another agent, or you) corrects it mid-run.

    uv run python examples/02_steering.py --steerer user         # you steer the agent from the terminal
    uv run python examples/02_steering.py --steerer user --target subagent   # ... you steer its subagent
    uv run python examples/02_steering.py                        # a supervisor agent steers the root agent
    uv run python examples/02_steering.py --target subagent      # ... steers a subagent directly

The worker writes a travel brief, one city per step, with a pause per city. The supervisor knows
requirements the worker was not told (each section must end with "Best month: <month>"). It
reads the brief as it grows and, when the worker deviates, injects a correction. The correction
lands after the worker's current tool call, before its next step: no restart, no lost work.

--target root:      the worker is the session's own (root) agent.
--target subagent:  a `lead` agent delegates the task to a `worker` subagent; the supervisor steers
                    the subagent itself (`session.subagent(job)` gives a handle to inject into).
--steerer agent:    the supervisor is an LLM session that judges the brief (default). You can type too.
--steerer user:     you are the supervisor. The terminal is a live console (examples/_console.py): the
                    worker's thinking, replies and tool calls scroll by, the status bar shows what it is
                    doing and how far the brief is, and every line you type is injected at once as
                    `USER: <line>`. Try, after the first section: "end every section with a line
                    `Best month: <month>`, the earlier ones too". `!line` also cuts the running tool
                    (the `sleep`) short; `/stop` interrupts; `/tui` prints how to watch the same session
                    in OpenCode's TUI; `/quit` ends early. Each city waits --pause seconds (10 when you
                    steer), to give you time. Without a terminal (or with --script) a scripted
                    message is sent after the first section instead.
"""
import argparse
import asyncio
import re

from _common import MODEL, say, tracer_from_env, workspace
from _console import Console

from opencode_client import (Agent, OpencodeServer, RunError, Session, may_launch, read_only, write_config,
                             write_only_in)
from opencode_client.logview import load, summary_lines

CITIES = ["Lisbon", "Oslo", "Kyoto", "Lima"]


def task(pause: int) -> str:
    return (f"Write out/brief.md, a short travel brief on these cities, in this order: {', '.join(CITIES)}. "
            f"For each city, one at a time: first run `sleep {pause}` with your shell tool (research time), "
            "then rewrite out/brief.md with all sections so far plus a new section `## <City>` of 2-3 "
            "sentences. Never do two cities in one step. When all cities are done, reply DONE.")


HIDDEN_REQUIREMENTS = ("The client wants every city section to end with its own line `Best month: <month>` "
                       "(the best month to visit), and temperatures, if any, in Celsius only.")
SUPERVISOR_PROMPT = (
    "You supervise a worker agent that writes a document. You know the client's requirements, which the "
    f"worker was not told: {HIDDEN_REQUIREMENTS} Each message gives you the document as it is now. Reply with "
    "exactly `OK` if it meets the requirements so far, or `STEER: <one short instruction to the worker>` if "
    "it does not. Do not repeat a correction the worker is already following.")
WORKER_PROMPT = ("You work autonomously on the task you are given. Messages that start with `SUPERVISOR:` or "
                 "`USER:` come from the people you work for: follow them from then on, and fix earlier work "
                 "if they ask.")
LEAD_PROMPT = ("Delegate the task you get to the worker subagent, word for word, then wait for its report. A "
               "supervisor watches the worker and may steer it directly; that is expected, do not relaunch "
               "or second-guess it. When the worker reports, relay its summary in two sentences.")


def agents() -> list[Agent]:
    return [
        Agent("worker", "Writes documents step by step", prompt=WORKER_PROMPT, model=MODEL, mode="all",
              permissions=write_only_in("out")),
        Agent("lead", "Delegates writing tasks to the worker", prompt=LEAD_PROMPT, model=MODEL, mode="primary",
              permissions=read_only() + may_launch("worker")),
        Agent("supervisor", "Checks work against requirements", prompt=SUPERVISOR_PROMPT, model=MODEL,
              mode="primary", permissions=read_only() + may_launch()),
    ]


class Steerer:
    """Finds the session to steer and sends corrections to it."""

    def __init__(self) -> None:
        self.target: Session | None = None
        self.found = asyncio.Event()
        self.sent: list[tuple[int, str]] = []  # (sections written when sent, text)

    def set_target(self, session: Session) -> None:
        self.target = session
        self.found.set()

    async def steer(self, text: str, sections: int, interrupt: bool = False) -> None:
        if self.target is None or self.target.idle:
            say("not steering: the worker is not running")
            return
        await self.target.inject(text, interrupt=interrupt)
        self.sent.append((sections, text))
        say(f"steered ({sections} sections written):", text)


def sections(brief: str) -> list[str]:
    return [s for s in re.split(r"(?m)^## ", brief)[1:]]


async def supervise_with_agent(server: OpencodeServer, steerer: Steerer, brief_path, done: asyncio.Event) -> None:
    supervisor = await server.session(agent="supervisor")
    last = ""
    await steerer.found.wait()
    while not done.is_set():
        await asyncio.sleep(6)
        brief = brief_path.read_text() if brief_path.exists() else ""
        if not brief.strip() or brief == last:
            continue
        last = brief
        verdict = (await supervisor.prompt(f"The document now:\n\n{brief}")).text.strip()
        say("supervisor:", verdict.splitlines()[0][:150])
        if verdict.upper().startswith("STEER"):
            await steerer.steer("SUPERVISOR: " + verdict.split(":", 1)[-1].strip(), len(sections(brief)))


async def scripted_user(steerer: Steerer, brief_path, done: asyncio.Event) -> None:
    """Without a terminal: the line you would type, sent once the first section is written."""
    await steerer.found.wait()
    while not done.is_set() and not (brief_path.exists() and sections(brief_path.read_text())):
        await asyncio.sleep(1)
    if not done.is_set():
        await steerer.steer("USER: change of requirements: end every city section with its own line "
                            "`Best month: <month>`. Add it to the sections you already wrote too.",
                            len(sections(brief_path.read_text())))


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["root", "subagent"], default="root")
    parser.add_argument("--steerer", choices=["agent", "user"], default="agent")
    parser.add_argument("--pause", type=int, help="seconds of `sleep` per city (default 3; 10 when you steer)")
    parser.add_argument("--script", action=argparse.BooleanOptionalAction, default=None,
                        help="--steerer user: send a scripted message (default: only without a terminal)")
    args = parser.parse_args()

    work, logs = workspace("steering")
    write_config(work, agents())
    brief_path = work / "out" / "brief.md"
    steerer = Steerer()
    done = asyncio.Event()
    say(f"workdir {work}; target={args.target}, steerer={args.steerer}")

    async with await OpencodeServer.start(directory=work, log_dir=logs, tracer=tracer_from_env()) as server:
        async def on_background(job: dict) -> None:
            if job.get("agent") == "worker" and steerer.target is None:
                steerer.set_target(await session.subagent(job))
                say("worker subagent started:", job.get("childSessionID"))

        if args.target == "root":
            session = await server.session(agent="worker")
            steerer.set_target(session)
        else:
            session = await server.session(agent="lead", on_background=on_background)

        def brief_sections() -> int:
            return len(sections(brief_path.read_text())) if brief_path.exists() else 0

        async def typed(text: str, interrupt: bool) -> None:  # a line you type goes to the worker
            if interrupt and args.target == "subagent":  # see Session.inject: it would cancel the subagent
                say("(a subagent's tool is not cut short: your line lands right after it)")
            await steerer.steer("USER: " + text, brief_sections(), interrupt)

        def status() -> str:
            who = "not started" if steerer.target is None else ("worker (subagent)" if args.target == "subagent"
                                                                else "worker")
            return f"brief: {brief_sections()}/{len(CITIES)} sections · you steer: {who}"

        async with Console(session, name="lead" if args.target == "subagent" else "worker", on_line=typed,
                           status=status) as console:
            interactive_user = args.steerer == "user" and console.interactive
            pause = args.pause or (10 if interactive_user else 3)
            script = (args.steerer == "user" and not console.interactive) if args.script is None else args.script
            supervisors = []
            if args.steerer == "agent":
                supervisors.append(supervise_with_agent(server, steerer, brief_path, done))
            if script:
                supervisors.append(scripted_user(steerer, brief_path, done))
            if interactive_user:
                say("you supervise the worker: type a line to steer it (it lands before its next step).")
            supervisor_tasks = [asyncio.create_task(s) for s in supervisors]
            try:
                turn = await session.prompt(task(pause), timeout=900)
                say("finished:", turn.text.strip().splitlines()[-1][:200] if turn.text.strip() else "(no text)")
            except RunError as e:  # e.g. you typed /stop
                say("the run ended early:", e)
            finally:
                done.set()
                for t in supervisor_tasks:  # the worker is done (or you quit): no more supervising
                    t.cancel()
                await asyncio.gather(*supervisor_tasks, return_exceptions=True)

    brief = brief_path.read_text() if brief_path.exists() else ""
    print("\n" + brief)
    marked = [s.splitlines()[0] for s in sections(brief) if re.search(r"(?mi)^\**best month", s)]
    print(f"steering messages: {len(steerer.sent)}")
    for n, text in steerer.sent:
        print(f"  after {n} section(s): {text[:120]}")
    print(f"sections with 'Best month': {len(marked)}/{len(sections(brief))} {marked}")
    print(f"\nlog of the whole tree: {session.log.path}")
    for line in summary_lines(load(session.log.path), session.log.path):
        print("   ", line)


if __name__ == "__main__":
    asyncio.run(main())
