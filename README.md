# opencode-client

An async Python client for [OpenCode 2](https://opencode.ai) agents. It starts (or connects to) an
`opencode serve`, runs agent sessions, and lets your code take part while they work:

- **prompt** an agent and get its answer, **thinking**, tool calls and tokens;
- **steer** it mid-run (`inject`), or **interrupt** it, whether it is the main agent or a subagent;
- give it a **team** of subagents with their own prompts, models and effort, and **permissions**
  (e.g. read-only everywhere except one folder);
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
from opencode_client import OpencodeServer

async def main():
    work = Path("work")
    work.mkdir(exist_ok=True)                   # the agent's project directory
    async with await OpencodeServer.start(directory=work, log_dir="logs",
                                          model="opencode-go/glm-5.4#low") as server:
        session = await server.session()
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

Each example is one runnable file in `examples/`, with its usage in its docstring.

| example | what it shows |
|---|---|
| `01_quickstart.py` | prompt, thinking, steering a running agent, reading the log |
| `02_thinking_check.py` | thinking is logged, across 8 models and for a subagent; prints a table |
| `03_steering.py` | an agent works autonomously; a supervisor **agent** or a **user** steers it mid-run. `--target root` or `--target subagent` (steer the subagent directly) |
| `04_decision_windows.py` | decide within a time window on new data; then results arrive in parts until the next window; you can type to steer at any time |
| `05_scheduled_team.py` | a lead agent with predefined subagents (prompt, model, effort), run on a schedule, read-only except `reports/` |
| `06_mlflow_live_trace.py` | a long run with subagents, traced live in MLflow |

Results of running them on 2026-12-06 are in [docs/findings.md](docs/findings.md).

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
- Thinking needs effort: at `low`/`none` many models think little or not at all, and OpenAI,
  Anthropic and Google models return a summary rather than the raw thinking.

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

Client records: `run.started`, `turn` (end of a run: text, thinking, tools, tokens, or the error),
`subagent.turn`, `inject.queued`/`inject.delivered`, `interrupt`, `auto_continue`, `permission`,
`background.started`/`background.ended`, `fork`, `compact`, `resync`, `closed`. In code:
`opencode_client.logview.load(path)`, `thinking(records)` and `timeline(records)`.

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

Tell the parent agent (in its prompt) that a supervisor may steer its subagents. Otherwise it may
distrust a subagent that changes course and re-launch the task. A supervisor can itself be an
agent: `03_steering.py` feeds the work so far to a supervisor session and injects whatever
corrections it replies with.

### Decide within a time window, then reason about results

The pattern in `04_decision_windows.py` uses one long-lived session, so the agent remembers earlier
windows:

| event | call |
|---|---|
| a window opens with new data | `interrupt()` if still busy, then `prompt(text, timeout=deadline, interrupt_on_timeout=True)` |
| the deadline nears | `inject("N s left, decide now")` |
| the deadline passes | `TimeoutError` (the run was interrupted): apply a fallback and `inject` a note |
| a part of the results arrives | `inject(part, wake=True)`: starts a run if idle, steers it if busy |
| the user types | `inject("USER: ...", wake=True)`: same, in any phase |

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
- opencode enforces the rules: a denied call fails with `Permission denied: edit` and the agent
  carries on. Your `on_permission` callback sees only rules whose effect is `ask`.
- Subagents run in the background. Each round is logged in the lead's log as a `subagent.turn` record.
- "On a regular basis": call the run in a loop (`--every` in `05_scheduled_team.py`), or start the
  script with `--runs 1` from cron or a systemd timer.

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
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python examples/03_steering.py
```

Every example traces when `MLFLOW_TRACKING_URI` is set. In code:
`OpencodeServer.start(..., tracer=MlflowTracer(uri, experiment="name"))`. There is one trace per run,
with model steps, tool calls and subagents as spans.

## Tests

```bash
uv run pytest -m "not integration and not mlflow"     # unit tests, no model or network
uv run pytest -m integration                          # live, against opencode (free models by default)
OPENCODE_TEST_MODEL=opencode-go/glm-5.4#low uv run pytest -m integration
```

## Layout

```
src/opencode_client/
  server.py       start/connect to `opencode serve`; server.session(agent=..., model=...)
  session.py      prompt, inject, interrupt, subagent(), fork, compact, logging
  agents.py       Agent + permission helpers -> opencode.json
  logview.py      read a log: timeline and thinking summary (python -m opencode_client.logview)
  turn.py         Turn: text, reasoning, tool calls, tokens, subagents
  state.py        when a session tree is idle (pure, event-driven)
  events.py       the server's event stream
  autocontinue.py AutoContinue, FileExists
  tracing.py      log records -> spans; mlflow_tracer.py: the MLflow backend
examples/         runnable use cases (see above); _common.py holds their shared helpers
tests/            unit tests (fake server) and live integration tests
docs/findings.md  what was verified live; docs/design/: design notes and plans
infra/mlflow/     MLflow tracking server (docker compose)
```
