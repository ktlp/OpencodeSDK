# opencode Python client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An async Python package that drives an opencode 1.19 server: prompt, full logging (incl. reasoning), mid-run context injection, fork, compact.

**Architecture:** Talk to the server's HTTP API with `httpx`; one background task consumes the `/event` SSE stream and routes events per session to JSONL logs and waiters. Mid-run injection goes through a file queue that a small opencode plugin (`tool.execute.after`) drains into the next tool result; leftovers are delivered by Python as a message when the session goes idle.

**Tech Stack:** Python 3.12, `httpx`, `asyncio`, `pytest` + `pytest-asyncio`, `uv`; TypeScript plugin run by opencode's Bun runtime.

**Spec:** `docs/superpowers/specs/2026-11-28-opencode-python-client-design.md`

## Global Constraints

- Python `>=3.12` (existing `.venv`, CPython 3.12.3); opencode server `>=1.19`.
- Only runtime dependency: `httpx`. Do **not** use the `opencode-ai` PyPI package (its `session.chat()` crashes 1.19); remove it from the venv.
- Default model: provider `opencode`, model `big-pickle` (free, exposes reasoning).
- Message body shape: `{"parts": [...], "model": {"providerID": ..., "modelID": ...}, "noReply"?: bool, "system"?: str}`.
- Log file per session: `<log_dir>/<sessionID>.jsonl`, default `log_dir = Path("logs")`. One JSON object per line, always with keys `ts` (ISO-8601 UTC) and `kind`.
- Log kinds: `event`, `turn`, `inject.queued`, `inject.delivered`, `fork`, `compact`, `permission`.
- Injection marker (exact text, one block per item, appended to the tool output):
  `"\n\n[External update received while you were working | id=<item_id>]\n<text>"`
- Env vars passed to the server we start: `OPENCODE_INJECT_ROOT=<inject_root>`, `OPENCODE_CONFIG_CONTENT={"plugin":["file://<abs path to inject.ts>"]}` (verified on 1.19: loads the plugin without touching the work directory).
- Plugin hook (verified on 1.19): `"tool.execute.after": async (input, output)`; `input.sessionID`; mutate `output.output` (string). The mutation is persisted in history.
- Queue protocol: `<inject_root>/<sessionID>/<item_id>.json` (written as `.tmp` then renamed); claim = rename `.json` → `.claimed` (only one claimant wins); delete after use. Item JSON: `{"id", "text", "wake", "queued_at"}`. `item_id` = `inj_` + 12 hex chars, prefixed by a zero-padded `time.time_ns()` so lexical order = queue order: filename `<ns>_<item_id>.json`.
- Permission reply: `POST /session/{sid}/permissions/{permissionID}` body `{"response": "once"|"always"|"reject"}`.
- Integration tests are marked `@pytest.mark.integration` and need `opencode` on PATH plus network.

## Review Focus

- A run that fails (provider error, `session.error`) must make `prompt()` raise `RunError`, return the session to idle, and still drain queued injections. → Task 6.
- The SSE stream dropping (server hiccup) must not leave sessions stuck "busy": the bus reconnects and re-syncs status from `GET /session/status`. → Task 3.
- Long agentic runs must not hit HTTP read timeouts: `prompt(wait=True)` = `prompt_async` + wait for idle via events, never a long-held request. → Task 5.
- `fork()` / `compact()` while a run is in progress must raise `SessionBusyError`, not corrupt the run. → Task 8.
- A broken queue (missing/unreadable inject root) must never break the tool call in the plugin. → Task 4.

---

### Task 1: Project scaffold + session log

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/opencode_client/__init__.py`, `src/opencode_client/log.py`, `tests/test_log.py`, `tests/conftest.py`

**Interfaces:**
- Produces: `SessionLog(path: Path)` with `write(kind: str, **fields) -> None` (appends one JSON line with `ts`, `kind`, fields; creates parent dirs) and `read() -> list[dict]`.

- [ ] **Step 1: Scaffold**
  - `git init` in the project root; `.gitignore`: `.venv/`, `logs/`, `__pycache__/`, `.pytest_cache/`.
  - `pyproject.toml`: name `opencode-client`, `requires-python = ">=3.12"`, dependencies `["httpx>=0.27"]`, optional `dev = ["pytest>=8", "pytest-asyncio>=0.24"]`, hatchling build with `src/` layout, package data includes `opencode_client/plugin/*.ts`. `[tool.pytest.ini_options]`: `asyncio_mode = "auto"`, `markers = ["integration: needs opencode + network"]`.
  - Run `uv sync --extra dev` (removes `opencode-ai` from `.venv` as extraneous).
- [ ] **Step 2: Write failing tests** in `tests/test_log.py`:
  - `test_write_appends_json_lines`: two writes → `read()` returns 2 dicts; first has `kind == "turn"`, a parsable `ts`, and the passed fields.
  - `test_creates_parent_dirs`: path under a non-existent dir works.
- [ ] **Step 3:** Run `uv run pytest tests/test_log.py -v` → FAIL (import error).
- [ ] **Step 4:** Implement `SessionLog` in `src/opencode_client/log.py` (append mode, `json.dumps(..., ensure_ascii=False)`, flush per write).
- [ ] **Step 5:** Run tests → PASS.
- [ ] **Step 6: Commit** `chore: scaffold project; feat: session JSONL log`.

### Task 2: Injection queue (Python side) + marker

**Files:**
- Create: `src/opencode_client/queue.py`, `tests/test_queue.py`

**Interfaces:**
- Produces:
  - `@dataclass InjectItem(id: str, text: str, wake: bool, queued_at: str)`
  - `InjectQueue(root: Path)`: `enqueue(session_id: str, text: str, wake: bool = False) -> InjectItem`; `claim_all(session_id: str) -> list[InjectItem]` (claims in queue order, deletes claimed files, returns them); `pending(session_id) -> int`.
  - `format_marker(item: InjectItem) -> str` (exact marker from Global Constraints).
  - `find_marker_ids(text: str) -> list[str]` (ids of all markers in a string).

- [ ] **Step 1: Write failing tests:**
  - `test_enqueue_then_claim_returns_items_in_order` (3 items, texts preserved, order preserved).
  - `test_claim_is_exactly_once_under_concurrency`: enqueue 200 items; 8 threads call `claim_all` concurrently; union of returned ids == all 200 ids and no id appears twice.
  - `test_claim_ignores_tmp_files`: a stray `.tmp` file is not returned.
  - `test_enqueue_rejects_empty_text`: `ValueError` for `""` and whitespace-only.
  - `test_marker_roundtrip`: `find_marker_ids(format_marker(a) + format_marker(b)) == [a.id, b.id]`; marker equals the exact Global-Constraints string.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement per the queue protocol in Global Constraints (`os.replace` for the atomic renames; a failed claim rename = someone else won, skip).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: file-based injection queue with exactly-once claim`.

### Task 3: SSE parsing + event bus

**Files:**
- Create: `src/opencode_client/events.py`, `tests/test_events.py`

**Interfaces:**
- Produces:
  - `parse_sse(lines: Iterable[str]) -> Iterator[dict]` — yields the JSON of each `data:` event (multi-line `data:` joined with `\n`; blank line ends an event; ignores comments/other fields).
  - `EventBus(client: httpx.AsyncClient, *, reconnect_delay: float = 0.5)`:
    - `async start()` / `async stop()`; background task streams `GET /event`, reconnecting forever on any error; after each (re)connect calls registered `on_connect` callbacks.
    - `subscribe(session_id: str, handler: Callable[[dict], Awaitable[None] | None]) -> Callable[[], None]` (returns unsubscribe). Events are routed by `event["properties"]["sessionID"]`; events without it go only to `subscribe("*", ...)`.
    - `add_on_connect(cb: Callable[[], Awaitable[None]])`.

- [ ] **Step 1: Write failing tests:**
  - `test_parse_sse_basic` (two events), `test_parse_sse_multiline_data`, `test_parse_sse_ignores_comments`.
  - `test_bus_routes_by_session`: using `httpx.MockTransport` returning an SSE body with events for `ses_a` and `ses_b`; handler for `ses_a` receives only its events.
  - `test_bus_reconnects_and_calls_on_connect`: MockTransport whose first response ends (stream closes) and second yields one event; assert `on_connect` called ≥2 times and the event from the second connection is delivered.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement with `client.stream("GET", "/event", timeout=None)` and `aiter_lines()`; handler exceptions are caught and logged with `logging`, never kill the bus.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: SSE event bus with per-session routing and reconnect`.

### Task 4: Server launcher + injection plugin

**Files:**
- Create: `src/opencode_client/plugin/inject.ts`, `src/opencode_client/server.py`, `tests/test_plugin_integration.py`

**Interfaces:**
- Consumes: `EventBus` (Task 3), `InjectQueue` (Task 2).
- Produces:
  - `OpencodeServer` (async context manager):
    - `@classmethod async start(cls, directory: Path | None = None, *, port: int | None = None, inject_root: Path | None = None, log_dir: Path = Path("logs"), model: tuple[str, str] = ("opencode", "big-pickle"), startup_timeout: float = 30) -> OpencodeServer` — spawns `opencode serve --port <free port>` with `cwd=directory` and the two env vars from Global Constraints; default `inject_root` = a fresh temp dir; waits for `GET /global/health` 200; starts the `EventBus`.
    - `@classmethod async connect(cls, url: str, *, inject_root: Path, log_dir=..., model=...)` — for a server the user started (plugin must already be loaded with the same `OPENCODE_INJECT_ROOT`).
    - attributes: `url: str`, `http: httpx.AsyncClient` (base_url=url, timeout 30 s), `bus: EventBus`, `queue: InjectQueue`, `log_dir: Path`, `model: tuple[str, str]`.
    - `async close()` — stops bus, closes client, terminates the subprocess (SIGTERM, then kill after 5 s).
  - `plugin_path() -> Path` (via `importlib.resources`).
  - Plugin behaviour: on `tool.execute.after`, list `$OPENCODE_INJECT_ROOT/<input.sessionID>/*.json` sorted, claim each by renaming to `.claimed`, append `format_marker` text (same exact string as Python) to `output.output`, delete the claimed file. Entire body in `try/catch` that logs to `console.error` and returns without changing output.

- [ ] **Step 1: Write failing integration tests** (`@pytest.mark.integration`), each using `OpencodeServer.start(directory=tmp_path)`:
  - `test_server_starts_and_is_healthy`: `GET /global/health` is 200; after `close()` the process has exited.
  - `test_plugin_appends_queued_item_to_next_tool_result`: create a session via `POST /session`; enqueue `"PINEAPPLE-7"` via `server.queue`; send (raw httpx, `POST /session/{id}/message`) a prompt asking the model to run `echo hi` with its bash tool; then `GET /session/{id}/message` and assert some `tool` part's `state.output` contains the marker for that item id and `PINEAPPLE-7`, and `server.queue.pending(id) == 0`.
  - `test_plugin_failure_does_not_break_tool`: start with `inject_root` pointing to a path that is a regular **file** (so listing it fails); the same `echo hi` prompt yields a tool output containing `hi` and no marker.
- [ ] **Step 2:** Run `uv run pytest -m integration tests/test_plugin_integration.py -v` → FAIL.
- [ ] **Step 3:** Implement `inject.ts` and `server.py` as specified.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: server launcher and tool-result injection plugin`.

### Task 5: Session — prompt, logging, history

**Files:**
- Create: `src/opencode_client/session.py`, `tests/test_session_integration.py`
- Modify: `src/opencode_client/server.py` (add `session()`), `src/opencode_client/__init__.py` (exports)

**Interfaces:**
- Consumes: `OpencodeServer`, `EventBus.subscribe`, `SessionLog`.
- Produces:
  - `@dataclass Turn(message_ids: list[str], text: str, reasoning: str, tool_calls: list[dict], tokens: dict, cost: float, messages: list[dict])` — built from all assistant messages created by the run (`text`/`reasoning` = concatenation of those part types, in order).
  - `class RunError(Exception)` (carries the server error dict); `class SessionBusyError(Exception)`.
  - `OpencodeServer.session(session_id: str | None = None, *, on_permission=None) -> Session` (async; creates via `POST /session` when id is None).
  - `Session`: `id: str`, `log: SessionLog`, `busy: bool`;
    `async prompt(text: str, *, model: tuple[str, str] | None = None, system: str | None = None, wait: bool = True) -> Turn | None`;
    `async wait_idle(timeout: float | None = None) -> None`;
    `async messages() -> list[dict]`.
  - Behaviour: every event routed to the session is written as `kind="event", event=<raw>`. `prompt` snapshots existing message ids, marks `busy=True`, calls `POST /session/{id}/prompt_async`, and (if `wait`) awaits `session.idle`, then builds the `Turn` from new assistant messages, logs `kind="turn"` with the full `Turn` and returns it. `session.status` with `type != "idle"` sets `busy=True`; `session.idle` sets `busy=False`. On `bus` reconnect, re-sync `busy` from `GET /session/status`.

- [ ] **Step 1: Write failing integration tests:**
  - `test_prompt_returns_turn_with_text_and_reasoning`: prompt "Reply with exactly: PONG" → `"PONG" in turn.text`, `turn.reasoning != ""`, `turn.tokens` non-empty.
  - `test_log_contains_events_and_turn`: after a prompt, the session log has ≥1 `event` record with a `message.part.delta` or `message.part.updated` reasoning part, and exactly one `turn` record.
  - `test_long_run_exceeds_http_timeout`: server with `http` timeout set to 2 s; prompt the model to run `sleep 5; echo done` with bash → returns a `Turn` (no timeout error) whose `tool_calls` include the bash call.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: Session.prompt with event-driven completion and full logging`.

### Task 6: Injection

**Files:**
- Modify: `src/opencode_client/session.py`
- Test: `tests/test_inject_integration.py`, `tests/test_inject_unit.py`

**Interfaces:**
- Consumes: `InjectQueue`, `find_marker_ids`, `Session` internals.
- Produces: `async Session.inject(text: str, *, wake: bool = False) -> InjectItem`.
- Behaviour:
  - Always: `queue.enqueue(...)`, log `inject.queued` (`id`, `text`, `wake`).
  - If not busy: drain immediately (below).
  - On every `session.idle` (and when a `session.error` is followed by idle): drain.
  - Drain: `claim_all`; if none, return. Parts = one text part per item, each `format_marker(item).lstrip("\n")`. If any item has `wake`, send them with `prompt_async`; else `POST /session/{id}/message` with `noReply: true`. Log `inject.delivered` per item with `via="message"`.
  - On `message.part.updated` for a `tool` part with `state.status == "completed"`: for each id in `find_marker_ids(state.output)`, log `inject.delivered` with `via="tool_result"`, `callID`, `tool` (once per id).
  - `prompt()` raises `RunError` when a `session.error` event arrived during the run (after the session is idle again).

- [ ] **Step 1: Write failing tests:**
  - Unit (`test_inject_unit.py`, fake server via `httpx.MockTransport` + feeding events directly into the session handler): `test_idle_inject_sends_noreply_message` (request body has `noReply: true` and the marker id); `test_wake_inject_sends_prompt_async`; `test_error_then_idle_drains_queue` (feed `session.status busy`, `inject`, `session.error`, `session.idle` → one delivery request, `busy is False`); `test_tool_result_marker_logged_once` (same completed tool part event fed twice → one `inject.delivered` record).
  - Integration: `test_mid_run_injection_reaches_model_before_next_action`: `prompt(..., wait=False)` asking the model to run three bash steps `sleep 3; echo step1`, `… step2`, `… step3` one at a time, and to obey any external update it sees; when the first bash tool part reaches `running`, `inject("Stop all remaining steps and reply with exactly the word BANANA.")`; `wait_idle()`; assert a log record `inject.delivered` with `via == "tool_result"`, no `step3` in any tool output, and `"BANANA"` in the final text.
  - Integration: `test_leftover_injection_delivered_after_run`: inject while a no-tool prompt runs ("Write a 200-word story") → after idle, log has `inject.delivered` `via == "message"` and the item text appears in `messages()`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS (unit + integration).
- [ ] **Step 5: Commit** `feat: mid-run context injection with idle fallback`.

### Task 7: Permission callback

**Files:**
- Modify: `src/opencode_client/session.py`
- Test: `tests/test_inject_unit.py` → rename to `tests/test_session_unit.py` (keep existing tests)

**Interfaces:**
- Produces: `on_permission: Callable[[dict], Awaitable[str] | str] | None` on `Session` (returns `"once" | "always" | "reject"`); default rejects.
- Behaviour: on `permission.asked` for this session, call it with the event `properties`, `POST /session/{id}/permissions/{properties.id}` with `{"response": decision}`, log `kind="permission"` with request and decision. A callback exception → `"reject"` and the error is logged.

- [ ] **Step 1: Write failing unit tests:** `test_permission_default_rejects`, `test_permission_callback_decision_sent`, `test_permission_callback_error_rejects` (assert request path/body and log record).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: permission callback with reject default`.

### Task 8: Fork and compact

**Files:**
- Modify: `src/opencode_client/session.py`
- Test: `tests/test_session_integration.py`, `tests/test_session_unit.py`

**Interfaces:**
- Produces:
  - `async Session.fork(at_message_id: str | None = None) -> Session` — `POST /session/{id}/fork` (`{"messageID": ...}` only if given); new `Session` (same `on_permission`); log `kind="fork"` in **both** logs (`parent`, `child`, `at_message_id`).
  - `async Session.compact(model: tuple[str, str] | None = None) -> None` — `POST /session/{id}/summarize` with `providerID`/`modelID` (default server model); wait for `session.compacted` (timeout 300 s); log `kind="compact"`.
  - Both raise `SessionBusyError` if `busy`.

- [ ] **Step 1: Write failing tests:**
  - Unit: `test_fork_and_compact_refuse_while_busy`.
  - Integration: `test_fork_branches_history`: prompt "Remember the number 41."; fork; in the fork prompt "What number? Reply with only the number." → `"41" in turn.text`; parent's `messages()` count unchanged by the fork's prompt.
  - Integration: `test_compact_emits_compacted_and_keeps_facts`: two prompts, `compact()`, log has `compact` record; a following prompt "What number did I ask you to remember?" still answers `41`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat: fork and compact`.

### Task 9: Example script

**Files:**
- Modify: `main.py`

- [ ] **Step 1:** Rewrite `main.py` as an `asyncio` example using only the public API: start a server in the current directory, prompt, print text and reasoning, start a multi-step run with `wait=False`, `inject` mid-run, `wait_idle`, `fork`, `compact`, print the log path.
- [ ] **Step 2:** Run `uv run python main.py` → completes, prints text + reasoning, and `logs/<sessionID>.jsonl` contains `turn`, `inject.delivered`, `fork`, `compact` records.
- [ ] **Step 3:** Run the full suite `uv run pytest -v` (unit + integration) → all PASS.
- [ ] **Step 4: Commit** `docs: example of all five features`.
