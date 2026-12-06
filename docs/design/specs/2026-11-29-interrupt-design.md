# opencode Python client — interrupt

Date: 2026-11-29. Builds on the v2 and tracing designs; branch `feat/interrupt` (from
`feat/mlflow-tracing`).

## Intent

There was no way to stop a run. After `prompt(timeout=…)` gives up, opencode keeps going and
the session refuses `prompt()`/`fork()`/`compact()` until it finishes on its own; `inject()`
waits for the running tool, so a hung 20-minute command blocks a correction for 20 minutes.
The user asked for an interrupt: stop now, keep the session and its history.

## Verified live on 2.4.2 (2026-11-29)

- `POST /api/session/{id}/interrupt[?resume=true]` → `{"interrupted": bool}` (not wrapped in
  `data`). It **kills the running shell process at once**: `session.tool.failed`
  (`tool.execution`), `session.step.failed {error: {type: "aborted", message: "Step
  interrupted"}}`, `session.execution.interrupted`. The session is idle after and the next
  `prompt()` works; history keeps an `idle` message with outcome `interrupted`.
- **Interrupting the parent does not stop its background subagents**: the child's job stays
  `running` and its shell keeps going.
- `POST /api/experimental/job/{id}/cancel` → 204. The job goes `cancelled`, the child's shell is
  killed (`session.execution.interrupted` in the child), and a `<background-result …>` item is
  enqueued in the parent, which **wakes the parent for a new run** (it reacts to the cancel).
- `resume=true` with a steer item waiting: `execution.interrupted`, then at once
  `execution.started` and `inbox.delivered` of that item, then a new step: interrupt-and-redirect.
  (The resumed step itself hit the ChatGPT usage limit in the probe; the mechanics are verified.)

## Design

- `await session.interrupt(*, cancel_background=True, timeout=30) -> bool`: stops the tree and
  waits until the session is usable. Loop, driven by events: cancel every running job of the tree
  (once each), interrupt the root whenever a run is going that we have not interrupted yet
  (cancel results wake it), until idle (`cancel_background=False`: until the root is not running;
  background jobs keep going). Returns whether anything was stopped. Raises `TimeoutError` after
  `timeout`. Writes an `interrupt` record (a marker in the trace); the interrupted run itself
  ends as today: `prompt()` raises `RunError(session.interrupted)`.
- Inbox items that would wake the root but are still waiting after an interrupt without resume
  for a short grace period (default 2 s) are treated as not waking (moved to `quiet`), so the
  session does not look busy forever. (Not observed in the probes; defensive.)
- `await session.inject(text, interrupt=True)`: when a run is going, send the text as a waking
  steer item, then `interrupt?resume=true`: the running tool is cut short and the model acts on
  the text now. The run continues: the client ignores that one `execution.interrupted` (and its
  `aborted` step error), so `prompt()` still returns the run's Turn. When idle, it is
  `inject(text, wake=True)`.
- `prompt(..., timeout=T, interrupt_on_timeout=True)`: on timeout, interrupt (background
  included) before raising `TimeoutError`, leaving the session usable.

## Approaches considered

- Interrupt only the root (the raw endpoint): leaves subagents running and the session busy;
  not what "stop" means for a person. Kept as `cancel_background=False`.
- Delete waiting inbox items after interrupting: no delete endpoint was verified; the grace
  rule only changes our idle bookkeeping.
