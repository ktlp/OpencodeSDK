# Python client for opencode — design

Date: 2026-11-28
Project: `~/PycharmProjects/OpencodeSDK`

## Intent

Drive opencode (v1.19 server) from Python code with five capabilities:

1. Prompt an LLM.
2. Log every response in full, including reasoning ("thinking") tokens.
3. Inject information that arrives from outside into a conversation — including
   while the model is in the middle of a multi-step run, so that it sees the
   information **before its next action**, not after the whole run ends.
4. Fork a conversation.
5. Compact a conversation.

Why point 3 matters: in opencode today, a message sent while the model is
working is queued until the entire run finishes; meanwhile the model keeps
acting on stale information.

## Goals

- A small Python package that wraps the opencode server's HTTP API directly.
- Mid-run injection that lands at the next tool boundary and is permanently
  part of the conversation history.
- A complete, replayable log of each session.

## Non-goals

- A general-purpose replacement for the official SDK (only the five features).
- Supporting opencode versions older than 1.19.
- UI of any kind.

## Anti-goals (failure even if it "works")

- Injection that interrupts / aborts work in progress or discards a step.
- Injected content that the model saw but that is missing from the stored
  history (log and history must agree on what the model was told).
- Silently dropping an injected item (every item must reach the model exactly
  once, either via a tool result or via a message).

## Constraints / facts established

- The PyPI SDK `opencode-ai` 0.1.0a36 is out of date: its `session.chat()`
  sends flat `providerID/modelID`, which crashes the 1.19 server. We do not use
  it; we call the HTTP API with `httpx` (already installed).
- Relevant server endpoints (from the server's `/doc` OpenAPI spec):
  - `POST /session` create; `GET /session/{id}/message` history
  - `POST /session/{id}/message` send and wait (body: `parts`, `model:
    {providerID, modelID}`, optional `noReply`, `system`, `agent`, `variant`)
  - `POST /session/{id}/prompt_async` send and return immediately
  - `POST /session/{id}/fork` (optional `messageID`)
  - `POST /session/{id}/summarize` (`providerID`, `modelID`) — compaction
  - `POST /session/{id}/abort`, `GET /session/status`
  - `GET /event` server-sent event stream (text/reasoning/tool deltas, step
    start/end, `session.idle`, `session.status`, `session.compacted`, ...)
- opencode never processes a queued user message between steps of a run.
- opencode plugins (JS/TS) can hook `tool.execute.after`; the hook receives the
  tool result object **by reference** and may modify its `output` before the
  model sees it. Confirmed by reading the 1.19 binary. The modified output is
  what is stored as the tool result.
- Reasoning text only exists for models that expose it; many free models don't.

## Approaches considered

- **A. Append to the next tool result via a `tool.execute.after` plugin
  (chosen).** Lands before the next action, persisted in history, never
  interrupts. Limitation: mid-run delivery happens only at tool boundaries;
  if no further tool call happens, the item is delivered as a message once the
  run ends.
- B. `experimental.chat.messages.transform` hook, inserting a user message
  before every LLM call. Works without tool calls, but the change is
  transient (not in stored history), so history and what the model saw drift
  apart — violates an anti-goal unless separately reconciled.
- C. Pure Python abort-and-resume. No JS, but aborts in-flight steps (wasted
  tokens, possible lost partial work) and is race-prone — violates an
  anti-goal.

The user chose A.

## Design

### Components

1. **`opencode_client` Python package** (async, `asyncio` + `httpx`):
   - `OpencodeServer` — connect to a running server by URL, or start
     `opencode serve` as a subprocess (choosing a free port, waiting for
     `/global/health`, loading our plugin) and stop it on close.
   - `Session` — one opencode session:
     - `prompt(text, model=None, system=None, wait=True)` → final assistant
       message (text, reasoning, tool calls). `wait=False` uses
       `prompt_async` and returns immediately.
     - `inject(text, *, wake=False)` → see "Injection".
     - `fork(at_message_id=None)` → new `Session` (its own log file).
     - `compact(model=None)` → calls summarize; waits for `session.compacted`.
     - `messages()` → full history.
   - `EventLogger` — one background task per server subscribed to `/event`;
     routes events by `sessionID` to per-session JSONL logs and to waiters
     (e.g. "wait until idle").
2. **Injection plugin** `inject.ts` (~30–50 lines of TypeScript), shipped in
   this repo and loaded by the server we start.

### Logging

- One JSONL file per session: `logs/<sessionID>.jsonl`.
- Every event for that session from `/event` is appended verbatim with a local
  timestamp (this includes reasoning/text/tool deltas as they stream).
- After each turn completes, the final assistant message (all parts, including
  `reasoning` parts, token counts and cost) is appended as a `turn` record.
- Each injection is logged when queued and again when delivered (with how:
  `tool_result` or `message`), so it is auditable that every item arrived once.

### Injection (approach A)

Channel between Python and the plugin: a per-session queue **directory**,
`<inject_root>/<sessionID>/`, one file per item. Python writes `*.tmp` then
renames to `*.json` (atomic). Consumers claim an item by renaming it to
`*.claimed` (atomic; only one claimant wins), then delete it after use.
`inject_root` is passed to the server via an environment variable.

`Session.inject(text, wake=False)`:

- **Session busy** (a run is in progress): enqueue the item. On the next
  `tool.execute.after` for that session, the plugin claims all queued items and
  appends them to the tool's `output`:

  ```
  <original output>

  [External update received while you were working]
  <item text>
  ```

  The model reads it before its next action, and it is persisted as part of
  that tool result.
- **Run ends with items still queued** (no further tool call): on
  `session.idle`, Python claims leftovers and sends them as a message —
  `noReply: true` if `wake=False` (model sees it on its next turn), a normal
  prompt if `wake=True` (model responds now).
- **Session idle when `inject` is called**: send immediately as above
  (`noReply` or normal prompt depending on `wake`).

Busy/idle state comes from the event stream (`session.status` /
`session.idle`), with `GET /session/status` as the source of truth on startup.
The idle-drain step closes the race where a run ends just after an item is
enqueued.

### Fork and compact

- `fork(at_message_id=None)`: `POST /session/{id}/fork`; returns a new
  `Session` with its own log, first record noting the parent session and fork
  point.
- `compact(model)`: `POST /session/{id}/summarize`; uses the session's default
  model unless given. Refuses (raises) while the session is busy.

### Defaults (my calls)

- Async-first API; a thin sync wrapper is out of scope for now.
- Default model: `opencode/big-pickle` (free), overridable per client and per
  call. Reasoning logging is verified with a model that exposes reasoning.
- Package layout: `src/opencode_client/`, plugin in `plugin/inject.ts`,
  tests in `tests/`, managed with `uv` and the existing `.venv`; remove the
  unused `opencode-ai` dependency.
- Tests: unit tests for the queue (atomic claim, exactly-once) and event
  routing; integration tests against a real `opencode serve` with the free
  model, including a mid-run injection test (prompt the model to run several
  shell tool calls, inject partway, assert the item appears in a tool result
  and the model acts on it).
- `main.py` becomes a short example of all five features.

### Settled in review (my calls)

- **Parallel tool calls:** the first tool result to finish claims all queued
  items; the rest are untouched.
- **Subagents** (the `task` tool runs child sessions): injections target the
  session they were queued for; they reach the parent at its next tool result
  (the `task` call's own result at the latest), not the child.
- **Permission requests:** a headless run can stop and wait on a permission
  prompt. `Session` takes an `on_permission` callback (receives the request,
  returns allow-once / allow-always / reject); the default rejects, and the
  request and decision are logged.
- **Working directory:** `OpencodeServer(directory=...)` sets the directory the
  agent works in (defaults to the current directory).
- **Log location:** `logs/` under the current directory, configurable.

## Left to the builder

- Exact mechanism for loading the plugin into the server we start (project
  `.opencode/plugin/` directory vs. a `plugin` entry in config passed via
  environment). Verify against 1.19.
- Exact event type names and payload shapes for idle/status/compaction —
  read them from the server's `/doc` spec.
- Behaviour when the plugin cannot read the queue (log and continue; never
  break the tool call).
