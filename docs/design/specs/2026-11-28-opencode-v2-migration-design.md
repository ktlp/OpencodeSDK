# opencode Python client — migration to OpenCode 2

Date: 2026-11-28
Supersedes the injection/transport parts of `2026-11-28-opencode-python-client-design.md`
(intent, goals, anti-goals and logging carry over unless changed here).

## Intent

Same five capabilities — prompt, full logging incl. reasoning, outside-information
injection before the model's next action, fork, compact — now on OpenCode 2
(`@opencode/cli` 2.4.2, installed). Plus two new ones from the user:

6. **Auto-continue:** some models stop before the work is done. When the session
   (and its background work) goes idle and a user-supplied condition is not met
   (e.g. a file `DONE` does not exist), send a continue message, up to a limit.
7. **Background agents:** when the model starts a background subagent, the parent
   goes idle while the child works. Outside information that arrives in that
   window goes **to the parent**, and is waiting for it when it wakes.

Why migrate: v2 has native steering (an inbox with `steer` delivery: "delivers
before the agent's next model call, even mid-work"), so the v1 plugin + file
queue + drain machinery is no longer needed; v1 is no longer where opencode is
going (v1 plugins must be ported anyway).

## Verified on 2.4.2 (experiments on this machine, 2026-11-28)

- Server: `opencode serve --port P --hostname 127.0.0.1`; HTTP Basic auth, user
  `opencode`, password from env `OPENCODE_SERVER_PASSWORD`. Spec at `/openapi.json`.
- `POST /api/session` → session; `POST /api/session/{id}/model`
  `{"model": {"providerID", "id"}}` (204).
- `POST /api/session/{id}/prompt` `{"text", "delivery"?: "steer"|"queue",
  "resume"?: bool, "id"?: msg id (idempotent), "metadata"?}` — returns once
  queued. `resume: false` = add to inbox without starting the agent.
- **Steering mid-tool works:** a `steer` prompt sent while a shell tool ran was
  delivered right after that tool finished, before the next model call; the
  model obeyed it and skipped the remaining steps. Events:
  `session.inbox.enqueued` → `session.inbox.delivered`.
- `POST /api/experimental/session/{id}/wait` returns when the agent stops — but
  **not** when background subagents are still running.
- **Background subagent flow:** model calls tool `subagent` → returns at once →
  parent `session.execution.succeeded` (idle) → child session (has `parentID`,
  `session.created`) runs → on finish, a synthetic
  `<background-result kind="subagent" …>` item is enqueued in the parent and the
  parent wakes (`session.execution.started`) and continues.
  `experimental.job.updated` events carry `Job.Subagent{id, sessionID,
  childSessionID, status: running|completed|error|cancelled}`.
  `GET /api/experimental/job` lists active jobs (filterable by session).
- Event stream: `GET /api/event` (SSE), envelope `{id, created, type, data:
  {sessionID, …}, location, durable?}`; "volatile": slow consumers are dropped
  and events during disconnection are missed.
- Events used: `session.execution.{started,succeeded,failed,interrupted}`,
  `session.step.{started,ended,failed}`, `session.text.{delta,ended}`,
  `session.reasoning.{delta,ended}`, `session.tool.{called,success,failed}`,
  `session.inbox.{enqueued,delivered}`, `session.retry.scheduled`,
  `session.compaction.*`, `session.created` (with `parentID`), `permission.asked`,
  `experimental.job.updated`, `session.usage.updated`.
- Failures are reported, not retried forever: the free-tier limit produced
  `session.step.failed` + `session.execution.failed` with
  `error.type = "provider.free-limit"` and `retryAfterMs`.
- Fork `POST /api/session/{id}/fork {"before"?: msgID}`; compact
  `POST /api/session/{id}/compact {"delivery"?}` (steers by default); interrupt
  `POST /api/session/{id}/interrupt`; permission reply
  `POST /api/session/{id}/permission/{requestID}/reply {"decision":
  "once"|"always"|"reject", "message"?}`.
- Test model: ChatGPT Plus login works (`openai/gpt-6.2-astra-fast` reports 0
  reasoning tokens; a reasoning-capable ChatGPT model/variant is needed for the
  thinking tests).

### Verified while planning (same day)
- Health: `GET /api/info` → 200 with auth, 401 without.
- Model ref `{"providerID", "id", "variant"?}`. Reasoning text: `openai/gpt-6.2-sol`
  variant `high` on a long, open comparison prompt gave 874 reasoning tokens and
  five non-empty `reasoning` items (summaries like "**Checking Raft details**").
  Variant `medium`, or a short prompt at `high`, often gives 0 tokens or an
  empty reasoning item — reasoning text is the model's choice, not guaranteed.
- `GET /api/session/{id}/message`: newest first by `time.created` (not by id: a
  synthetic item keeps its enqueue-time id but gets its delivery time). Assistant
  message: `{type:"assistant", id, agent, model, content:[{type:"text",text} |
  {type:"reasoning",text} | {type:"tool",id,name,state:{status,input,content}}],
  tokens:{input,output,reasoning,cache:{read,write}}, cost, finish, time}`.
  Other types: `user`, `synthetic`, `idle` (`outcome`, `error`), `compaction`,
  `model-switched`.
- Client message ids: any string starting `msg_`; re-posting the same id returns
  the same message (idempotent, no duplicate).
- `resume:false` while idle: item sits in `GET /api/session/{id}/inbox`
  (`{data:[{id, type: user|synthetic|compaction|move, delivery, payload}]}`),
  session not active. **`delivery:"steer", resume:false` sent while the session
  runs is still delivered after the current tool** (model obeyed). So `inject`
  always sends `steer` + `resume=wake`; no need to branch on the client's view
  of "running", which could be stale.
- Background end, event order: `session.inbox.enqueued` (synthetic
  background-result, parent) → `experimental.job.updated` (completed) →
  parent `session.execution.started` → `inbox.delivered`. So "tree-idle" must
  also require no wake-capable item pending in the parent's inbox, or a client
  would see a false idle between the job finishing and the parent waking.
- Jobs: `GET /api/experimental/job?sessionID&kind&status` → `{data:[Job]}`;
  kinds `shell|subagent|image|video|codemode`; every job has `id, sessionID,
  status, time`; subagent adds `childSessionID, agent, description`. A child's
  own background shell is a job with the child's `sessionID`.
- `session.created` for a child carries `data.parentID`. `GET /api/session/active`
  → `{data:{<sessionID>: …}}` (empty when idle).
- Fork → `{data:{id, fork:{sessionID, boundary}}}`. `/compact {"delivery":"queue"}`
  while idle runs at once (no `resume` needed): `compaction.started` →
  `compaction.ended {text, tokens, model}` → `execution.succeeded`.

## Goals

- Same public Python API shape as v1 where it still makes sense
  (`OpencodeServer`, `Session.prompt/inject/fork/compact/messages/wait_idle`,
  `Turn`, `RunError`, `SessionBusyError`, permission callback, JSONL log).
- `inject()` built on native steering; no plugin, no file queue.
- Correct "done": a run is finished only when the session **and its background
  jobs** are idle.
- Auto-continue and background-window injection as first-class options.

## Non-goals

- Supporting opencode v1 any more (the v1 code is replaced, not kept beside it).
- A stream-stall watchdog (user chose auto-continue for "pausing" models; v2's
  per-provider `timeout` config covers hung provider requests).
- MLflow tracing — next step, designed separately on top of this.

## Anti-goals

- Injected information silently lost, or delivered twice.
- `prompt()` returning while background work started by the run is still going
  (unless the caller asked for that).
- Auto-continue looping forever, or continuing after a failure.

## Approaches

- **A. Native v2 HTTP API + event stream (chosen).** Steering, inbox, jobs,
  wait: all server-side. Smallest client, nothing to install into opencode.
- B. Port the v1 plugin to the v2 plugin API (`Plugin.define`, `execute.after`).
  Redundant with steering; plugin API details unverified (docs 404).
- C. Official `@opencode/sdk` (TypeScript) via a sidecar. Adds Node to every
  Python user; user prefers Python.

## Design

### Transport
- `OpencodeServer.start(directory, *, model, password=None, …)`: spawns
  `opencode serve` with a generated `OPENCODE_SERVER_PASSWORD`; `httpx` client
  with Basic auth; stderr captured to `<log_dir>/opencode-server.log` (was
  discarded in v1). `connect(url, password=…)` for an existing server.
- `EventBus` on `GET /api/event`: route by `data.sessionID`; reconnect on drop
  with a read timeout (server heartbeats; v1 deferred minor); after reconnect
  every Session re-syncs (status + jobs) because missed events are gone.
- `Session.close()` unregisters everything it registered (v1 deferred minor).

### State and "done"
- Session state = `running` (execution started, not ended) + set of running
  background jobs of this session tree (from `experimental.job.updated`,
  re-synced from `GET /api/experimental/job`).
- `idle` = not running and no running jobs. `wait_idle()` waits for that.
- `prompt(text, *, model=None, wait=True, until_idle="tree")`: sets model if
  given (`/model`), sends `/prompt`, waits for tree-idle (or `"session"` = first
  idle). Builds `Turn` from the assistant messages created since the prompt
  (including those after the parent woke from a background result).
  `execution.failed` → `RunError` (first error of the run, as in v1).

### Injection (`inject(text, *, wake=False)`)
- Parent running → `prompt(delivery="steer")` → before its next model call.
- Parent idle with background jobs running → `prompt(delivery="steer",
  resume=False)` → waits in the parent's inbox; delivered when the background
  result wakes the parent. (`wake=True` → `resume=True`: wake it now.)
- Fully idle → `wake=False`: `resume=False` (seen on the next run);
  `wake=True`: normal prompt (model responds now).
- Each item gets a client-generated message id (idempotent retries — a failed
  send is retried with the same id, never duplicated).
- Logged `inject.queued` on send and `inject.delivered` on
  `session.inbox.delivered` for that id (exactly-once audit).

### Auto-continue
- `Session(…, auto_continue=AutoContinue(condition, message="Continue. The task
  is not finished yet.", max_attempts=3))`; `condition: Callable[[Session],
  bool | Awaitable[bool]]` returns True when the work is done. Helper
  `FileExists(path)` (relative to the server directory).
- Evaluated each time the session becomes tree-idle after a run that ended
  successfully. Not met and attempts left → send `message` (counts as part of
  the same `prompt()` call; logged `auto_continue`). Never after
  `execution.failed`/interrupt. Attempts reset on each user `prompt()`.
- Exhausted → `prompt()` returns the `Turn` with `turn.completed = False`
  (no exception: the model did run successfully).

### Background agents
- `Session.background_jobs()` → current jobs; `on_background(job)` callback
  (non-blocking, like the permission callback) fires when a job starts — the
  hook for "use the time to pass information" (typically `inject()`, which
  routes to the parent's inbox as above).
- Child sessions: events logged into the parent's log (tagged by sessionID);
  their permission requests answered by the parent's callback (v1 fix #4 kept).

### Fork / compact / permissions
- `fork(before=None)` → new Session; logged in both. Refuses while not idle.
- `compact()` → `/compact` with `delivery="queue"` when idle; waits for
  `session.compaction.ended` or `.failed` (→ `RunError`). Refuses while not idle.
- Permissions: `permission.asked` → callback (default reject) → `/reply`;
  reply status checked (v1 deferred minor).

### Logging
- Same JSONL per session; all events verbatim; `turn` record for every run that
  `prompt()` waits on, including auto-continue rounds (v1 deferred minor:
  `wait=False` runs get their `turn` record when they finish).

## Kept / removed from v1
- Removed: `plugin/inject.ts`, `queue.py`, idle-drain logic, `OPENCODE_INJECT_ROOT`,
  `OPENCODE_CONFIG_CONTENT`, free-tier abort ruling (v2 fails runs itself).
- Kept: `log.py`, `events.py` (re-pointed), Session API shape, permission and
  subagent handling, first-error rule, review fixes' intent, test structure.

## Testing
- Unit tests against a fake v2 server (as in v1).
- Integration tests against `opencode serve` 2.4.2 with the ChatGPT login,
  model from `OPENCODE_TEST_MODEL` (default `openai/gpt-6.2-astra-fast`; a
  reasoning model for the thinking test). Mind ChatGPT plan usage limits.
- New integration tests: steer mid-tool; inject during a background subagent
  lands in the parent after the background result; auto-continue until a
  `DONE` file exists; `prompt()` waits for background jobs.

## Settled in review (my calls)
- `prompt()` while the session is not idle raises `SessionBusyError` — mid-run
  input goes through `inject()` (v1 silently let opencode queue it; with steer
  as v2's default, a stray `prompt()` would redirect the run).
- Auto-continue also runs after runs started by `inject(wake=True)`, since those
  are runs too; attempts reset only on a user `prompt()`.
- Work continues on a new branch `feat/opencode-v2` off `feat/opencode-client`
  (the v1 branch is unmerged; its history stays readable). The MLflow
  `infra/` stack is unaffected.

## Left to the builder
All four open items were resolved while planning (see "Verified while
planning"): message schema, job query params, reasoning model
(`openai/gpt-6.2-sol` variant `high`), compact needs no `resume`.

## Settled while planning (my calls)
- `inject()` always sends `delivery:"steer", resume:wake` (verified safe while
  running) instead of branching on running/idle.
- Tree-idle = parent not running, no running job in the tree, and no
  wake-capable inbox item pending for the parent: the client's own
  `resume:true` sends, `<background-result …>` synthetic items, and compaction
  items. (Found while building: a fork starts with a synthetic `<fork-notice>`
  in its inbox that does not wake it, so "any item" was wrong.)
- Model strings are `provider/model` with an optional `#variant`
  (`openai/gpt-6.2-sol#high`); `#` because `:` and `@` occur in real model ids.
- A run that ends in `session.execution.interrupted` raises `RunError` (type
  `session.interrupted`), like a failure; no auto-continue.
- `compact()` returns the summary text.
- Thinking integration test uses `openai/gpt-6.2-sol#high` with a long open
  comparison prompt (env `OPENCODE_REASONING_MODEL`); everything else uses
  `openai/gpt-6.2-astra-fast` (env `OPENCODE_TEST_MODEL`).
