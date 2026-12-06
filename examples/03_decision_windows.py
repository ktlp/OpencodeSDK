"""Decision windows: decide before a deadline, then reason about results that arrive in parts.

    uv run python examples/03_decision_windows.py                 # 3 windows, about 3 minutes
    uv run python examples/03_decision_windows.py --window 90 --deadlines 30,30,30

A simulated energy desk. Every `--window` seconds a window opens with new data (a demand
forecast and a price for the next delivery hour). The agent must answer `DECISION: BUY <MWh>`
within that window's deadline. Then the actual demand comes in, in parts, until the next window
opens, and the agent reflects on each part, so that the next decision is better informed.
You can type at any time (when run in a terminal): your line goes to the agent at once,
whatever it is doing. Without a terminal, a scripted "heatwave" warning is sent instead.

How it maps to the client (one long-lived session, so the agent remembers earlier windows):
- window opens:     if the agent is still busy reflecting, `interrupt()` it (the window has
                    priority), then `prompt(..., timeout=deadline, interrupt_on_timeout=True)`.
- deadline nears:   `inject("N s left ...")`: lands before the model's next step.
- deadline missed:  the prompt raises TimeoutError and was interrupted; a fallback decision is
                    applied and the agent is told about it (`inject`, seen on its next run).
- results arrive:   `inject(part, wake=True)`: starts a run when idle, steers the run when busy.
- user types:       `inject("USER: ...", wake=True)`: same; it lands in any phase.
The third window's deadline is very short by default, to show the missed-deadline path.
"""
import argparse
import asyncio
import random
import re
from dataclasses import dataclass, field

from _common import THINKING_MODEL, say, stdin_lines, tracer_from_env, workspace

from opencode_client import Agent, OpencodeServer, RunError, Session, SessionBusyError, may_launch, read_only, \
    write_config
from opencode_client.logview import load, summary_lines

TRADER_PROMPT = """You run the power purchasing desk for a small utility.
- A message `WINDOW <n> OPEN` gives you a forecast for the next delivery hour and a deadline. Within the
  deadline, reply with your reasoning in at most three sentences, ending with the line
  `DECISION: BUY <MWh>` (a whole number). Buying too little costs 2x the price per missing MWh; too
  much costs 0.5x the price per extra MWh.
- `RESULTS` messages bring the actual demand of an earlier window, in parts. Reply in one or two
  sentences: what it tells you about the forecasts. Do not make a decision then.
- `USER:` messages come from your manager: take them into account from then on. Reply in one sentence.
- Messages with a clock emoji remind you of the deadline: decide immediately.
Be brief: decisions have deadlines."""


@dataclass
class Window:
    n: int
    forecast: float
    price: float
    actual: list[float]  # actual demand per quarter hour
    deadline: float
    decision: float | None = None
    on_time: bool = False
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def bought(self) -> float:
        return self.decision if self.decision is not None else round(self.forecast)  # fallback: the forecast

    @property
    def cost(self) -> float:
        diff = sum(self.actual) - self.bought
        return round(diff * self.price * (2 if diff > 0 else -0.5), 1)


def simulate(windows: int, deadlines: list[float], seed: int) -> list[Window]:
    rng = random.Random(seed)
    out = []
    for n in range(1, windows + 1):
        forecast = round(100 + 8 * n + rng.uniform(-6, 6), 1)
        heat = 1.15 if n >= 2 else 1.0  # a heatwave from window 2 on: demand runs ~15% above forecast
        actual = [round(forecast / 4 * heat * rng.uniform(0.95, 1.05), 1) for _ in range(4)]
        out.append(Window(n, forecast, round(rng.uniform(45, 90), 1), actual, deadlines[min(n - 1, len(deadlines) - 1)]))
    return out


async def prompt_now(session: Session, text: str, timeout: float):
    """prompt() as soon as possible: interrupt whatever the agent is doing first."""
    while True:
        if not session.idle:
            await session.interrupt()
        try:
            return await session.prompt(text, timeout=timeout, interrupt_on_timeout=True)
        except SessionBusyError:  # e.g. a user line started a run in between: interrupt it too
            continue


async def remind(session: Session, deadline: float) -> None:
    await asyncio.sleep(deadline * 0.6)
    left = deadline * 0.4
    if session.state.running:
        await session.inject(f"⏰ {left:.0f} s left. Stop analysing and end with `DECISION: BUY <MWh>` now.")
        say(f"   reminder sent ({left:.0f} s left)")


async def decide(session: Session, w: Window) -> None:
    loop = asyncio.get_running_loop()
    start = loop.time()
    text = (f"WINDOW {w.n} OPEN. Next delivery hour: demand forecast {w.forecast} MWh (forecast error is "
            f"usually ±5%), price {w.price} EUR/MWh. Deadline: {w.deadline:.0f} seconds from now.")
    say(f"window {w.n} open: forecast {w.forecast} MWh at {w.price} EUR/MWh, deadline {w.deadline:.0f}s")
    reminder = asyncio.create_task(remind(session, w.deadline))
    try:
        turn = await prompt_now(session, text, w.deadline)
        match = re.search(r"DECISION:\s*\**\s*BUY\s*(\d+(?:\.\d+)?)", turn.text, re.I)
        if match:
            w.decision, w.on_time = float(match.group(1)), True
        w.notes.append(turn.text.strip().splitlines()[-1][:160] if turn.text.strip() else "")
    except TimeoutError:
        w.notes.append("deadline missed")
    except RunError as e:  # e.g. interrupted by something else
        w.notes.append(f"run failed: {e}")
    finally:
        reminder.cancel()
        w.seconds = loop.time() - start
    if w.decision is None:
        say(f"window {w.n}: NO DECISION in time; fallback BUY {w.bought:.0f} applied")
        await session.inject(f"Window {w.n}: you missed the deadline; the fallback (buy the forecast, "
                             f"{w.bought:.0f} MWh) was applied.")
    else:
        say(f"window {w.n}: DECISION BUY {w.decision:.0f} after {w.seconds:.1f}s")


async def results(session: Session, w: Window, until: float, parts: int) -> None:
    """The actual demand of window w, in `parts` messages spread until `until` (loop time)."""
    loop = asyncio.get_running_loop()
    parts = max(1, min(parts, len(w.actual)))
    size, extra = divmod(len(w.actual), parts)
    chunks, i = [], 0
    for p in range(parts):  # contiguous quarter hours per part
        n = size + (p < extra)
        chunks.append(w.actual[i:i + n])
        i += n
    gap = max(1.0, (until - loop.time()) / (len(chunks) + 1))
    seen: list[float] = []
    for k, chunk in enumerate(chunks, 1):
        await asyncio.sleep(gap)
        seen += chunk
        msg = (f"RESULTS window {w.n}, part {k}/{len(chunks)}: actual demand for {len(seen)} of 4 quarter hours: "
               f"{seen} MWh (forecast per quarter was {w.forecast / 4:.1f}); you bought {w.bought:.0f} MWh "
               f"for the hour.")
        await session.inject(msg, wake=True)
        say(f"   results part {k}/{len(chunks)} of window {w.n} sent")


async def user_input(session: Session, scripted_at: float | None) -> None:
    async def scripted() -> None:
        await asyncio.sleep(scripted_at)
        line = "USER: heads-up, a heatwave starts now: expect demand well above the forecasts for a while."
        await session.inject(line, wake=True)
        say("user (scripted):", line)

    task = asyncio.create_task(scripted()) if scripted_at is not None else None
    try:
        async for line in stdin_lines():
            await session.inject(f"USER: {line}", wake=True)
            say("user:", line)
    finally:
        if task is not None:
            await task


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--window", type=float, default=60, help="seconds between window openings")
    parser.add_argument("--deadlines", default="25,25,3", help="decision deadline per window, in seconds")
    parser.add_argument("--parts", type=int, default=3, help="result messages per window")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-script", action="store_true", help="do not send the scripted user message")
    args = parser.parse_args()
    windows = simulate(args.windows, [float(d) for d in args.deadlines.split(",")], args.seed)

    work, logs = workspace("windows")
    write_config(work, [Agent("trader", "Buys power in time windows", prompt=TRADER_PROMPT, model=THINKING_MODEL,
                              mode="primary", permissions=read_only() + may_launch())])
    async with await OpencodeServer.start(directory=work, log_dir=logs, tracer=tracer_from_env()) as server:
        session = await server.session(agent="trader")
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        scripted_at = None if args.no_script else args.window * 0.75  # during window 1's results
        typing = asyncio.create_task(user_input(session, scripted_at))
        say(f"{args.windows} windows of {args.window:.0f}s. Type a line any time to steer the trader.")
        for w in windows:
            opens = t0 + (w.n - 1) * args.window
            await asyncio.sleep(max(0.0, opens - loop.time()))
            await decide(session, w)
            closes = opens + max(w.deadline, w.seconds)  # results start once the window has closed
            await asyncio.sleep(max(0.0, closes - loop.time()))
            await results(session, w, opens + args.window - 3, args.parts)
        typing.cancel()
        try:
            await session.wait_idle(timeout=60)
        except TimeoutError:
            await session.interrupt()

    print(f"\n{'window':>6} {'deadline':>8} {'took':>6} {'decision':>9} {'forecast':>9} {'actual':>7} {'cost EUR':>9}")
    for w in windows:
        decision = f"{w.decision:.0f}" if w.decision is not None else f"{w.bought:.0f}*"
        print(f"{w.n:>6} {w.deadline:>7.0f}s {w.seconds:>5.1f}s {decision:>9} {w.forecast:>9} "
              f"{sum(w.actual):>7.1f} {w.cost:>9}")
    print("* = deadline missed, fallback applied")
    print(f"\nlog: {session.log.path}")
    for line in summary_lines(load(session.log.path), session.log.path):
        print("   ", line)


if __name__ == "__main__":
    asyncio.run(main())
