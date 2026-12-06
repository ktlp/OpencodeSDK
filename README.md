# opencode-client

An async Python client for [OpenCode 2](https://opencode.ai) agents. It starts (or connects to) an
`opencode serve`, runs agent sessions, and lets your code take part while they work:

- **prompt** an agent and get its answer, **thinking**, tool calls and tokens;
- **steer** it mid-run (`inject`), or **interrupt** it, whether it is the main agent or a subagent;
- give it a **team** of subagents with their own prompts, models and effort, and **permissions**
  (e.g. read-only everywhere except one folder);
- keep it **running when model calls fail**: retries, fallback models, stall detection, subagent
  revival, server restarts;
- **log** everything to one JSONL file per session tree, subagents included, and read it with a
  timeline viewer; optionally **trace** live to MLflow.

## Setup

1. Install [OpenCode](https://opencode.ai) 2.x (`opencode --version`) and log in to a provider:
   `opencode auth login` (OpenCode Go, OpenAI, Anthropic, ...). `opencode models` lists what you can use.
2. Install the client with [uv](https://docs.astral.sh/uv/): `uv sync --extra dev`.
3. Run the quickstart: `uv run python examples/01_quickstart.py`.

The examples use OpenCode Go models (`opencode-go/...`). To use others, set `OPENCODE_MODEL`
(routine steps, default `opencode-go/glm-5.4#low`) and `OPENCODE_THINKING_MODEL` (default
`opencode-go/kimi-k3.1-pro#high`).

## Quickstart

```python
import asyncio
from pathlib import Path
from opencode_client import OpencodeServer, Resilience

async def main():
    work = Path("work")
    work.mkdir(exist_ok=True)                   # the agent's project directory
    async with await OpencodeServer.start(directory=work, log_dir="logs",
                                          model="opencode-go/glm-5.4#low") as server:
        session = await server.session(resilience=Resilience(fallback_models=["opencode-go/minimax-m4#low"]))
        turn = await session.prompt("Is 1001 prime? Think it through.", model="opencode-go/kimi-k3.1-pro#high")
        print(turn.text)                    # the answer
        print(turn.reasoning)               # the model's thinking
        print(turn.tokens["reasoning"])     # thinking tokens
        print(session.log.path)             # logs/<session id>.jsonl

asyncio.run(main())
```

`OpencodeServer.start(directory=...)` runs `opencode serve` in `directory`: the agent reads,
writes and runs commands there. The examples use a fresh temp directory, never this repo.

## Examples

Each example is one runnable file in `examples/`, with its options in its docstring.

| example | what it shows |
|---|---|
| `01_quickstart.py` | prompt, thinking, steering a running agent, reading the log |
| `02_steering.py` | an agent works autonomously; a supervisor **agent** steers it mid-run, or **you** do from a live console (`--steerer user`). `--target root` or `--target subagent` (steer the subagent directly) |
| `03_decision_windows.py` | decide within a time window on new data; then results arrive in parts until the next window. You watch it live and steer it as its manager, in any phase |
| `04_scheduled_team.py` | a lead agent with predefined subagents (prompt, model, effort), run on a schedule, read-only except `reports/` |
| `05_resilience.py` | the agent finishes its work while a third of its model calls fail and the server is killed now and then |

Set `MLFLOW_TRACKING_URI` to trace any of them live (see [Trace in MLflow](#trace-in-mlflow)).

### Steer it yourself, live

`02_steering.py --steerer user` and `03_decision_windows.py` turn the terminal into a live console
(`examples/_console.py`, standard library only):

```
[  31.4s] → trader   RESULTS window 1, part 2/2: actual demand for 4 of 4 quarter hours: [25.6, ...
[  31.7s] you        heatwave coming: demand will run 15% above forecast, buy accordingly
[  31.7s] → trader   USER: heatwave coming: demand will run 15% above forecast, buy accordingly
[  39.7s] trader     thinking: Respond one sentence acknowledge from then. ...
[  39.7s] trader     Understood—I'll base future purchases on 115% of the demand forecast to account for ...
[  46.2s] trader     DECISION: BUY 132
 0:44 │ trader: thinking (467 chars) "…target80th percentile. Error ±5%" │ window 2/2: DECIDE, deadline in 15s
steer> _
```

What the agent receives, thinks, says and does (subagents included) scrolls by. The status bar
shows what it is doing at this moment and where the example is (window, time left). Type on the
bottom line:

| you type | what happens |
|---|---|
| a line | `inject("USER: <line>", wake=True)`: lands after the running tool, before the model's next step; an idle agent starts a run on it |
| `!line` | the same, and the running tool is cut short (`interrupt=True`; not for subagents, see below) |
| `/stop` | `session.interrupt()`: the agent stops and keeps its history |
| `/tui` | prints the command that opens **OpenCode's own TUI** on the same session, for another terminal |
| `/quit` | ends the example early (its summary still prints) |

In OpenCode's TUI (`OPENCODE_SERVER_PASSWORD=... opencode --server <url> --session <id>`) you
watch the session rendered natively. A message you send there while the agent runs is delivered as
a steer too, before its next step, and the client's `prompt()` returns the steered result.
Without a terminal (piped, CI) the examples send a scripted message instead; `--script` forces it.

To use the console in your own code:

```python
from _console import Console    # examples/_console.py

async with Console(session, name="trader", status=lambda: "window 2: 9 s left") as console:
    await session.prompt("...")   # or your own loop; typed lines are injected meanwhile
print(console.sent)               # the lines you sent
```

`Console(on_line=...)` replaces what a typed line does, e.g. to steer a subagent instead of the root.

## How to

### Choose a model and its effort

Models are `provider/model#variant`. The variant is the reasoning effort, and each model has its own
set: `opencode-go/glm-5.4#high`, `opencode-go/claude-haiku-5-5#max`, `openai/gpt-6.2-sol#high`.
`GET /api/model` on the server lists every model with its `variants`. Set the model per server
(`OpencodeServer.start(model=...)`), per session (`server.session(model=...)`), per prompt
(`session.prompt(..., model=...)`) or per agent (`Agent(model=...)`).

### Read the thinking

- `turn.reasoning` is the thinking text of a run, and `turn.tokens["reasoning"]` the thinking tokens.
- `turn.subagents` has one record per subagent round of that run, each with its own `reasoning`,
  `text`, `tool_calls` and `tokens`.
- The log has every thinking block as it ends (`session.reasoning.ended`), for every session of the tree.
- Thinking needs effort: at `low`/`none` many models think little or not at all, so use `#high` to
  read it. OpenAI, Anthropic and Google models return a summary rather than the raw thinking. Some
  providers send the thinking text but report 0 thinking tokens.

### Read a log

One file per session tree: `<log_dir>/<session id>.jsonl`. It has every OpenCode event of the
session and of its subagents, plus the client's own records.

```bash
uv run python -m opencode_client.logview logs/ses_abc.jsonl              # timeline: who thought/said/did what
uv run python -m opencode_client.logview logs/ses_abc.jsonl --summary    # thinking per session
```

```
+   7.2s  analyst      [thinking] I need to read data.txt, then write out/analysis.md ...
+   7.2s  analyst      [tool] read {"path": ".../data.txt"}
+  12.8s  analyst      [tool failed] write: Permission denied: edit
+  35.6s  root (lead)  [turn] tokens in=9425 out=574 thinking=3 completed=True

session                models                                       steps blocks   chars think tok  out tok
root (lead)            opencode-go/glm-5.4#low                          3      0       0         3      574
analyst                opencode-go/kimi-k3.1-pro#high                   8      7    3083       636      674
```

Client records:
- `run.started`, and `turn` at the end of a run (text, thinking, tools, tokens, or the error);
- `subagent.turn`;
- `inject.queued`/`inject.delivered`/`inject.interrupt_skipped`, `interrupt`, `auto_continue`, `permission`;
- `recover`, `stall`, `server.exited`;
- `background.started`/`background.ended`, `fork`, `compact`, `resync`, `closed`.

In code: `opencode_client.logview.load(path)`, `thinking(records)` and `timeline(records)`.

### Steer a running agent

```python
run = asyncio.create_task(session.prompt("...long task..."))
await session.inject("Change of plan: ...")            # lands after the current tool call
await session.inject("Stop that, do X", interrupt=True) # cuts the running tool short
await session.interrupt()                               # stop; the session keeps its history
```

`inject` works in any state: running, it lands before the model's next step. Idle with background
work, it waits for the next wake-up. Fully idle, it is seen on the next run, or starts one with
`wake=True`.

**Steer a subagent directly.** Get a handle to it from the background job and inject into it:

```python
async def on_background(job):                      # called when a subagent starts
    worker = await session.subagent(job)
    await worker.inject("SUPERVISOR: also cover X")

session = await server.session(agent="lead", on_background=on_background)
```

`inject(..., interrupt=True)` on a subagent handle does not cut its tool short: OpenCode cancels a
subagent's job when its session is interrupted, and its parent would stop waiting for it. The text
is delivered after the running tool instead (logged as `inject.interrupt_skipped`).

Tell the parent agent (in its prompt) that a supervisor may steer its subagents. Otherwise it may
distrust a subagent that changes course and re-launch the task. A supervisor can itself be an
agent: `02_steering.py` feeds the work so far to a supervisor session and injects whatever
corrections it replies with.

### Decide within a time window, then reason about results

The pattern in `03_decision_windows.py` uses one long-lived session, so the agent remembers earlier
windows:

| event | call |
|---|---|
| a window opens with new data | `interrupt()` if still busy, then `prompt(text, timeout=deadline, interrupt_on_timeout=True)` |
| the deadline nears | `inject("N s left, decide now")` |
| the deadline passes | `TimeoutError` (the run was interrupted): apply a fallback and `inject` a note |
| a part of the results arrives | `inject(part, wake=True)`: starts a run if idle, steers it if busy |
| you type (live console) | `inject("USER: ...", wake=True)`: same, in any phase |

### Give an agent a team, with read-only files

Define the agents in Python and write them to `opencode.json` in the project directory, before
starting the server:

```python
from opencode_client import (Agent, may_launch, no_outside_access, no_shell, read_only,
                             write_config, write_only_in)

write_config(work, [
    Agent("lead", "Writes the daily report", mode="primary", model="opencode-go/glm-5.4#low",
          prompt="You produce the daily report ...",
          permissions=write_only_in("reports") + no_shell() + no_outside_access()
                      + may_launch("analyst", "reviewer")),
    Agent("analyst", "Computes the figures", model="opencode-go/kimi-k3.1-pro#high",
          prompt="You are a careful data analyst ...", permissions=read_only(), steps=15),
    Agent("reviewer", "Checks a report", model="opencode-go/minimax-m4#medium",
          prompt="Check every figure ...", permissions=read_only()),
])
server = await OpencodeServer.start(directory=work, log_dir=logs)
session = await server.session(agent="lead")
```

- Permission rules are `{action, resource, effect}`, checked in order; **the last match wins**.
  `write_only_in("reports")` is `[edit * deny, edit reports/* allow]`. `edit` covers every file-writing
  tool. `rule(action, resource, effect)` writes any other rule.
- Shell commands can write files, so for read-only agents the shell is off (`read_only()`). They read
  with the read/glob/grep tools.
- OpenCode enforces the rules: a denied call fails with `Permission denied: edit` and the agent
  carries on. This does not depend on the model's cooperation. Your `on_permission` callback sees only
  rules whose effect is `ask`.
- Subagents run in the background. Each round is logged in the lead's log as a `subagent.turn` record.
- "On a regular basis": call the run in a loop (`--every` in `04_scheduled_team.py`), or start the
  script with `--runs 1` from cron or a systemd timer.

### Keep the agent running when model calls fail

Model calls fail: provider outages, rate limits, dropped connections, requests that hang, expired
keys, regions or quotas, malformed answers. Two layers handle this.

**OpenCode** retries transient errors itself (5xx, 429, dropped connections, timeouts), with backoff,
for about a minute and a half. It fails at once on errors a retry cannot fix (auth, malformed output).
A request that hangs is noticed only after its provider's `headerTimeout` (5 minutes by default).

**A `Resilience` policy** on the session handles everything that gets through:

```python
from opencode_client import Resilience

policy = Resilience(
    fallback_models=["opencode-go/minimax-m4#low", "openai/gpt-6.2-sol#high"],
    attempts=2,          # tries per model before the next one
    backoff=5,           # seconds, doubling with each failure in a row (max_backoff=300)
    stall_timeout=120,   # a model call silent this long is interrupted and continued
    on_failure=alert,    # called with every recovery record, e.g. to page someone
)
session = await server.session(agent="lead", resilience=policy)
turn = await session.prompt("...")   # returns when the work is done, whatever failed meanwhile
```

| failure | what the client does |
|---|---|
| the run fails (OpenCode gave up) | waits, then continues the run with "continue where you left off", on the same model and then on the next fallback. The session keeps its history, so finished work is not redone |
| auth, region, unknown model, quota, malformed output | switches to the next model at once |
| context too long | compacts the conversation, then continues |
| a model call goes silent for `stall_timeout` | interrupts it and continues (tool calls may take as long as they need) |
| a subagent's run fails or stalls | revives it, on a fallback model if needed. Its parent is told so it waits instead of relaunching; the session stays busy until the subagent reports |
| `opencode serve` exits | the server restarts it on the same port (`OpencodeServer.start(restart=True)`, the default); sessions re-sync and the run continues |

With `forever=True` (the default) the model chain starts over after the last fallback, so the agent
never gives up; with `forever=False`, `prompt()` raises `RunError` once every model failed. A
user's `interrupt()` is never undone by the policy. After a recovered run, the session goes back to
its first model. `05_resilience.py` shows all of it under injected faults.

### Other features

- `session.fork()` branches the conversation, and `session.compact()` summarizes it.
- `server.session(auto_continue=AutoContinue(FileExists("DONE"), message="Continue."))` nudges the
  agent until a condition holds.
- `server.session(on_permission=callback)` answers `ask` permission requests (rejected by default).
- `prompt(..., wait=False)` returns at once. `session.wait_idle()` waits for the run, background work included.
- `OpencodeServer.connect(url, password=...)` attaches to a server you started yourself.

### Trace in MLflow

```bash
cp infra/mlflow/.env.example infra/mlflow/.env       # set passwords
docker compose -f infra/mlflow/docker-compose.yml up -d --build   # UI: http://localhost:5000
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python examples/02_steering.py
```

In code: `OpencodeServer.start(..., tracer=MlflowTracer(uri, experiment="name"))`. There is one trace
per run, with model steps, tool calls and subagents as spans.

## Tests

```bash
uv run pytest -m "not integration and not mlflow"     # unit tests, no model or network
uv run pytest -m integration                          # live, against opencode (free models by default)
OPENCODE_TEST_MODEL=opencode-go/glm-5.4#low uv run pytest -m integration
```

## Layout

```
src/opencode_client/
  server.py       start/connect to `opencode serve` (restarts it if it exits); server.session(...)
  session.py      prompt, inject, interrupt, subagent(), fork, compact, recovery, logging
  resilience.py   Resilience: retries, fallback models, stall timeout
  agents.py       Agent + permission helpers -> opencode.json
  logview.py      read a log: timeline and thinking summary (python -m opencode_client.logview)
  turn.py         Turn: text, reasoning, tool calls, tokens, subagents
  state.py        when a session tree is idle (pure, event-driven)
  events.py       the server's event stream
  autocontinue.py AutoContinue, FileExists
  tracing.py      log records -> spans; mlflow_tracer.py: the MLflow backend
examples/         runnable use cases (see above); helpers: _common.py, _console.py (live console), _fault_proxy.py
tests/            unit tests (fake server) and live integration tests
infra/mlflow/     MLflow tracking server (docker compose)
```
