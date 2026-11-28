# opencode Python client — OpenCode 2 migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the v1 client (plugin + file queue) with one built on OpenCode 2's native API: steering inbox, background jobs, event stream; add auto-continue and background-window injection.

**Architecture:** Pure pieces first: `ModelRef`, `Turn`, and `TreeState`, which turns events into running/jobs/inbox state and says when the session tree is idle. Then the transport (`EventBus`, `OpencodeServer`) and an async `Session` that drives runs over HTTP and waits on `TreeState` through an `asyncio.Condition`. No code runs inside opencode.

**Tech Stack:** Python ≥3.12, asyncio, httpx, pytest + pytest-asyncio, uv; `opencode` CLI 2.4.2 (`@opencode/cli`).

**Spec:** `docs/superpowers/specs/2026-11-28-opencode-v2-migration-design.md` (it says what it carries over from the v1 spec, `docs/superpowers/specs/2026-11-28-opencode-python-client-design.md`).

## Global Constraints

- Python `>=3.12`. Runtime dependency: `httpx>=0.27` only. Dev: `pytest>=8`, `pytest-asyncio>=0.24`, `asyncio_mode = "auto"`.
- Server: `opencode serve --port P --hostname 127.0.0.1`. HTTP Basic auth: user `opencode`, password from env `OPENCODE_SERVER_PASSWORD`. All endpoints are under `/api/…`; every JSON response is `{"data": …}`, so unwrap `["data"]`.
- No opencode plugin, no file queue. Do not set `OPENCODE_INJECT_ROOT` or `OPENCODE_CONFIG_CONTENT`.
- Logs: one JSONL file per session at `<log_dir>/<sessionID>.jsonl`, written by `SessionLog`. Server stdout and stderr go to `<log_dir>/opencode-server.log`.
- Model strings: `provider/model[#variant]`, for example `openai/gpt-6.2-sol#high`.
- Auto-continue defaults: `message="Continue. The task is not finished yet."`, `max_attempts=3`.
- Integration tests:
  - Marked `integration`; they use the ChatGPT login.
  - Test model: env `OPENCODE_TEST_MODEL`, default `openai/gpt-6.2-astra-fast`.
  - Reasoning model: env `OPENCODE_REASONING_MODEL`, default `openai/gpt-6.2-sol#high`.
  - Mind the ChatGPT plan usage: run an integration file only in the step that names it.
- Unit test command: `uv run pytest -m "not integration" -q`.
- Never commit `infra/mlflow/.env`. Work on branch `feat/opencode-v2`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Event stream drops mid-run** (server restart, network blip). Expected: `prompt()` still returns once the run ends, because a resync re-reads `/api/session/active`, the jobs list and the inbox. → Task 4, `test_resync_after_missed_end_releases_prompt`.
2. **Gap between a background job finishing and the parent waking.** The `background-result` item is enqueued before the job's "completed" event. Expected: no false idle, so `prompt()` does not return early. → Task 2, `test_background_result_pending_keeps_tree_busy`.
3. **Transport error while sending.** Expected:
   - retried with the same message id, so there is no duplicate;
   - final failure raises and logs `inject.failed`;
   - the session is not left looking busy.

   → Task 5, `test_send_retries_with_same_id` and `test_failed_inject_does_not_leave_session_busy`.
4. **Two `prompt()` calls at once.** Expected: the second raises `SessionBusyError`, so the session must look busy before the first `await`. → Task 4, `test_concurrent_prompt_raises_busy`.
5. **Permission callback raises, returns junk, or the reply POST fails.** Expected: the request is rejected (or the error logged), and event handling is not blocked. → Task 7, `test_permission_callback_error_rejects` and `test_permission_reply_failure_is_logged`.

---

## File structure

| File | Responsibility |
|---|---|
| `src/opencode_client/model.py` (new) | `ModelRef`: parse `provider/model#variant`, JSON form |
| `src/opencode_client/turn.py` (new) | `Turn` from v2 assistant messages, `RunError`, token summing |
| `src/opencode_client/state.py` (new) | `TreeState`: pure event → state machine (running, tree sessions, jobs, inbox) |
| `src/opencode_client/autocontinue.py` (new) | `AutoContinue`, `FileExists` |
| `src/opencode_client/events.py` (modify) | `EventBus` on `/api/event`, route by `data.sessionID`, read timeout, removable on-connect |
| `src/opencode_client/server.py` (rewrite) | spawn/connect with auth, server log, session factory |
| `src/opencode_client/session.py` (rewrite) | `Session`: prompt/inject/wait/fork/compact/permissions/background/auto-continue, logging |
| `src/opencode_client/log.py` | unchanged |
| `src/opencode_client/queue.py`, `plugin/inject.ts` | deleted (Task 4) |
| `tests/test_model.py`, `test_turn.py`, `test_state.py`, `test_autocontinue.py` (new) | unit |
| `tests/test_events.py` (modify), `tests/test_session_unit.py` (rewrite) | unit |
| `tests/test_queue.py`, `test_plugin_integration.py`, `test_inject_integration.py` (v1) | deleted (Task 4) |
| `tests/test_session_integration.py` (rewrite), `test_inject_integration.py` (new, Task 5), `test_autocontinue_integration.py`, `test_fork_compact_integration.py` (new) | integration |
| `tests/conftest.py`, `main.py` | updated |

---

### Task 1: ModelRef and Turn

**Files:**
- Create: `src/opencode_client/model.py`, `src/opencode_client/turn.py`
- Test: `tests/test_model.py`, `tests/test_turn.py`

**Interfaces:**
- Produces:
  - `ModelRef` (frozen dataclass: `provider: str`, `id: str`, `variant: str | None = None`):
    - `ModelRef.parse(value: str | ModelRef) -> ModelRef` raises `ValueError` if there is no `/` or a part is empty;
    - `.to_json() -> dict` returns `{"providerID", "id"}`, plus `"variant"` when set;
    - `str(ref)` gives back the string form.
  - `RunError(Exception)`: `__init__(self, error: dict)`, attribute `.error`. Its message is `error.get("message") or error.get("type") or str(error)`.
  - `Turn` (dataclass):
    - fields `message_ids: list[str]`, `text: str`, `reasoning: str`, `tool_calls: list[dict]`, `tokens: dict`, `cost: float`, `completed: bool = True`, `messages: list[dict] = field(repr=False, default_factory=list)`;
    - `Turn.from_messages(messages: list[dict], *, completed: bool = True) -> Turn`;
    - `.to_record() -> dict` returns every field, for the `turn` log line.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_model.py
import pytest
from opencode_client.model import ModelRef

def test_parse_with_and_without_variant():
    assert ModelRef.parse("openai/gpt-6.2-sol#high") == ModelRef("openai", "gpt-6.2-sol", "high")
    assert ModelRef.parse("ollama/llama3:8b") == ModelRef("ollama", "llama3:8b", None)
    assert ModelRef.parse("openrouter/meta/llama-4") == ModelRef("openrouter", "meta/llama-4", None)

def test_json_and_str_roundtrip():
    ref = ModelRef.parse("openai/gpt-6.2-sol#high")
    assert ref.to_json() == {"providerID": "openai", "id": "gpt-6.2-sol", "variant": "high"}
    assert ModelRef("openai", "x").to_json() == {"providerID": "openai", "id": "x"}
    assert str(ref) == "openai/gpt-6.2-sol#high" and ModelRef.parse(ref) is ref

@pytest.mark.parametrize("bad", ["gpt", "/x", "openai/", "openai/x#"])
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        ModelRef.parse(bad)
```

```python
# tests/test_turn.py — messages are newest first, as GET /api/session/{id}/message returns them
from opencode_client.turn import RunError, Turn

def asst(mid, created, content, tokens=None, cost=0.0):
    return {"type": "assistant", "id": mid, "time": {"created": created}, "content": content,
            "tokens": tokens or {"input": 1, "output": 2, "reasoning": 0, "cache": {"read": 0, "write": 0}},
            "cost": cost}

MSGS = [
    {"type": "idle", "id": "msg_i", "time": {"created": 40}, "outcome": "succeeded"},
    asst("msg_b", 30, [{"type": "text", "text": "done"}],
         {"input": 5, "output": 1, "reasoning": 3, "cache": {"read": 7, "write": 0}}, 0.5),
    {"type": "synthetic", "id": "msg_s", "time": {"created": 20}},
    asst("msg_a", 10, [{"type": "reasoning", "text": "**Plan**"}, {"type": "reasoning", "text": ""},
                       {"type": "tool", "id": "call_1", "name": "shell",
                        "state": {"status": "completed", "input": {"command": "ls"}, "content": []}},
                       {"type": "text", "text": "listing"}]),
]

def test_from_messages_orders_oldest_first_and_keeps_only_assistant():
    turn = Turn.from_messages(MSGS)
    assert turn.message_ids == ["msg_a", "msg_b"]
    assert turn.text == "listing\ndone"
    assert turn.reasoning == "**Plan**"
    assert turn.tool_calls == [{"id": "call_1", "name": "shell", "status": "completed", "input": {"command": "ls"}}]
    assert turn.tokens == {"input": 6, "output": 3, "reasoning": 3, "cache": {"read": 7, "write": 0}}
    assert turn.cost == 0.5 and turn.completed is True

def test_incomplete_flag_and_record():
    rec = Turn.from_messages(MSGS, completed=False).to_record()
    assert rec["completed"] is False and rec["message_ids"] == ["msg_a", "msg_b"] and len(rec["messages"]) == 2

def test_run_error_message():
    assert str(RunError({"type": "provider.free-limit", "retryAfterMs": 5})) == "provider.free-limit"
    assert str(RunError({"type": "x", "message": "quota"})) == "quota"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_model.py tests/test_turn.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'opencode_client.model'` (and the same for `.turn`).

- [ ] **Step 3: Implement `model.py` and `turn.py`**

- `parse`: split on the first `/`, then split the rest on the last `#`.
- `Turn.from_messages`:
  - Keep only `type == "assistant"`, sorted by `time.created` ascending.
  - Join non-empty text and reasoning items with `"\n"`.
  - Sum tokens recursively (move `_add_tokens` from the v1 `session.py`).

- [ ] **Step 4: Run them to verify they pass**

Run: `uv run pytest tests/test_model.py tests/test_turn.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/model.py src/opencode_client/turn.py tests/test_model.py tests/test_turn.py
git commit -m "feat(v2): ModelRef with variants; Turn from v2 assistant messages"
```

---

### Task 2: TreeState — when is the session tree idle

**Files:**
- Create: `src/opencode_client/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Produces `TreeState(root: str)`. Attributes:
  - `root`;
  - `sessions: set[str]` (root plus descendants);
  - `running: bool` (root execution);
  - `jobs: dict[str, dict]` (running jobs in the tree, keyed by job `id`);
  - `pending: set[str]` (wake-capable inbox ids for root);
  - `quiet: set[str]` (ids sent with `resume=False`).

  Methods and properties:
  - `involves(event: dict) -> bool`: true when `data.sessionID ∈ sessions`, or a job event's `data.info.sessionID ∈ sessions`, or a `session.created` whose `data.parentID ∈ sessions`.
  - `apply(event: dict) -> list[tuple[str, dict]]` returns transitions `("child.added", {"sessionID", "parentID"})`, `("job.started", job)`, `("job.ended", job)`, `("inbox.delivered", {"inboxID"})`.
  - `expect(message_id: str, *, wake: bool) -> None`: `wake` adds the id to `pending`, otherwise to `quiet`.
  - `forget(message_id: str) -> None` removes it from both.
  - `reset(*, active: bool, jobs: list[dict], inbox: list[dict]) -> None`, used by resync.
  - `session_idle` property: `not running and not pending`.
  - `idle` property: `session_idle and not jobs`.

  Event rules:
  - **Execution:** for root, `session.execution.started` sets `running=True`; `.succeeded`, `.failed` and `.interrupted` set it to `False`.
  - **New session:** `session.created` whose `data.parentID` is in the tree adds `data.sessionID` to `sessions`.
  - **Jobs:** `experimental.job.updated` (job is `data.info`) applies only when `info.sessionID` is in the tree.
    - `running` stores the job and returns `job.started` the first time.
    - Any other status pops it and returns `job.ended` (only if it was stored).
    - A subagent job also adds its `childSessionID` to `sessions`.
  - **Inbox:** for root, `session.inbox.enqueued` adds `inboxID` to `pending` unless it is in `quiet`. `session.inbox.delivered` removes it from both sets and returns `inbox.delivered`.
  - **Reset:**
    - `running = active`;
    - add each job's `childSessionID` until nothing more is added;
    - `jobs` = running jobs in the tree;
    - `pending` = inbox ids minus `quiet`;
    - `quiet` keeps only ids still in the inbox.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_state.py
from opencode_client.state import TreeState

R, C = "ses_root", "ses_child"
def ev(t, sid=R, **data): return {"type": t, "data": {"sessionID": sid, **data}}
def job(status, sid=R, kind="subagent", jid="job_1", child=C):
    info = {"kind": kind, "id": jid, "sessionID": sid, "status": status, "time": {"started": 1}}
    if kind == "subagent": info |= {"childSessionID": child, "agent": "general", "description": "d"}
    return {"type": "experimental.job.updated", "data": {"info": info}}

def test_prompt_lifecycle():
    s = TreeState(R)
    assert s.idle
    s.expect("msg_p", wake=True); assert not s.idle          # busy before any event arrives
    s.apply(ev("session.inbox.enqueued", inboxID="msg_p"))
    s.apply(ev("session.execution.started"))
    assert s.apply(ev("session.inbox.delivered", inboxID="msg_p")) == [("inbox.delivered", {"inboxID": "msg_p"})]
    assert not s.idle
    s.apply(ev("session.execution.succeeded")); assert s.idle and s.session_idle

def test_background_result_pending_keeps_tree_busy():
    # verified order: enqueued(background-result) -> job completed -> execution.started
    s = TreeState(R)
    s.apply(ev("session.execution.started"))
    assert s.apply(job("running")) == [("job.started", job("running")["data"]["info"])]
    assert C in s.sessions
    s.apply(ev("session.execution.succeeded"))
    assert s.session_idle and not s.idle
    s.apply(ev("session.inbox.enqueued", inboxID="msg_bg"))
    [(kind, _)] = s.apply(job("completed")); assert kind == "job.ended"
    assert not s.idle                                       # result still waiting to wake the parent
    s.apply(ev("session.execution.started")); s.apply(ev("session.inbox.delivered", inboxID="msg_bg"))
    s.apply(ev("session.execution.succeeded")); assert s.idle

def test_quiet_inject_does_not_block_idle():
    s = TreeState(R)
    s.expect("msg_q", wake=False)
    s.apply(ev("session.inbox.enqueued", inboxID="msg_q"))
    assert s.idle

def test_grandchild_jobs_count():
    s = TreeState(R)
    s.apply({"type": "session.created", "data": {"sessionID": C, "parentID": R}})
    s.apply(job("running", sid=C, kind="shell", jid="sh_1"))
    assert not s.idle and s.involves(ev("session.step.started", sid=C))
    assert not s.involves(ev("session.step.started", sid="ses_other"))
    s.apply(job("completed", sid=C, kind="shell", jid="sh_1")); assert s.idle

def test_foreign_jobs_ignored():
    s = TreeState(R)
    assert s.apply(job("running", sid="ses_other")) == [] and s.idle

def test_reset_rebuilds_tree_and_pending():
    s = TreeState(R)
    s.expect("msg_q", wake=False)
    running_child_shell = job("running", sid=C, kind="shell", jid="sh_1")["data"]["info"]
    sub = job("running")["data"]["info"]
    s.reset(active=False, jobs=[running_child_shell, sub],
            inbox=[{"id": "msg_q", "type": "user"}, {"id": "msg_bg", "type": "synthetic"}])
    assert C in s.sessions and set(s.jobs) == {"job_1", "sh_1"}
    assert s.pending == {"msg_bg"} and s.quiet == {"msg_q"} and not s.running
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_state.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'opencode_client.state'`.

- [ ] **Step 3: Implement `TreeState` in `src/opencode_client/state.py`** per the rules in Interfaces. Use no I/O and no asyncio.

- [ ] **Step 4: Run them to verify they pass**

Run: `uv run pytest tests/test_state.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/state.py tests/test_state.py
git commit -m "feat(v2): TreeState — idle means root idle, no tree jobs, no wake-capable inbox items"
```

---

### Task 3: EventBus on `/api/event`

**Files:**
- Modify: `src/opencode_client/events.py`
- Test: `tests/test_events.py`

**Interfaces:**
- Produces:
  - `EventBus(client, *, reconnect_delay=0.5, read_timeout: float | None = 60)`.
  - `subscribe(key, handler) -> Callable[[], None]`. Keys are a session id, `"*"` (events without a sessionID) or `"**"` (all events).
  - `add_on_connect(cb) -> Callable[[], None]` now **returns a remover**.
  - `start()`, `stop()`, `connected`.
  - Streams `GET /api/event` with `httpx.Timeout(10, read=read_timeout)`. A read timeout is an ordinary disconnect: reconnect, then the on-connect callbacks run.
  - Routes by `event["data"]["sessionID"]`.
  - `parse_sse` is unchanged.

- [ ] **Step 1: Update the tests**

- `ev()` builds `{"id": "evt_1", "type": t, "data": {"sessionID": sid}}`, with `data` empty when there is no sid.
- The fake stream serves `/api/event`.
- Add:

```python
async def test_on_connect_remover_stops_callbacks(): ...
    # register cb, call the returned remover, force a reconnect (the stream ends); cb ran once only
async def test_read_timeout_reconnects(): ...
    # MockTransport handler that raises httpx.ReadTimeout on the first stream, serves an event on the second;
    # the handler for that event's session is called and connected was set twice
```

Existing tests that check routing and the `"**"` fan-out keep their assertions, now against the `data` envelope.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_events.py -q`
Expected: FAIL. Routing tests receive nothing, because the code still reads `properties` and `/event`.

- [ ] **Step 3: Implement the changes in `events.py`**

- [ ] **Step 4: Run them to verify they pass**

Run: `uv run pytest tests/test_events.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/events.py tests/test_events.py
git commit -m "feat(v2): event bus on /api/event with read timeout and removable on-connect"
```

---

### Task 4: Server and Session core (prompt, wait, resync, logging); remove v1

**Files:**
- Rewrite: `src/opencode_client/server.py`, `src/opencode_client/session.py`, `tests/test_session_unit.py`, `tests/test_session_integration.py`, `tests/conftest.py`, `src/opencode_client/__init__.py`
- Create: `tests/fakes.py` (the fake v2 server, the `ev()` / `run_events()` / `ASSISTANT()` / `until()` helpers, and a `make_session(tmp_path, **session_kwargs)` factory; later tasks' unit tests import from it)
- Delete: `src/opencode_client/queue.py`, `src/opencode_client/plugin/`, `tests/test_queue.py`, `tests/test_plugin_integration.py`, `tests/test_inject_integration.py`
- Modify: `pyproject.toml`, only if hatchling lists the plugin dir. Remove any `.ts` include.

**Interfaces:**
- Consumes: `ModelRef`, `Turn`, `RunError` (Task 1); `TreeState` (Task 2); `EventBus` (Task 3); `SessionLog(path).write(kind, **fields)` and `.read()`.
- Produces:
  - **`OpencodeServer`:**
    - `__init__(self, http, bus, *, directory: Path | None = None, log_dir=Path("logs"), model: str | ModelRef | None = None, proc=None)`; attributes `http`, `bus`, `directory`, `log_dir`, `model: ModelRef | None`, `password`.
    - `start(directory=None, *, port=None, password=None, log_dir=Path("logs"), model=None, startup_timeout=30, http_timeout=30)`. It generates `secrets.token_urlsafe(24)` when `password` is None, sets env `OPENCODE_SERVER_PASSWORD`, sends stdout and stderr to `<log_dir>/opencode-server.log`, polls `GET /api/info` until 200 and fails fast if the process exits, then starts the bus and waits for `connected`.
    - `connect(url, *, password, directory=None, log_dir=Path("logs"), model=None, http_timeout=30)`.
    - `session(session_id=None, *, on_permission=None, on_background=None, auto_continue=None) -> Session`. When creating, it calls `POST /api/session {}` → `data.id`, then `POST /api/session/{id}/model {"model": model.to_json()}` if `self.model` is set. It always ends with `await session.resync()`.
    - `close()`. The class is an async context manager.
  - **`SessionBusyError(Exception)`.**
  - **`Session`:**
    - `Session(server, session_id, *, on_permission=None, on_background=None, auto_continue=None)`; attributes `id`, `server`, `log`, `state: TreeState`.
    - It subscribes one `"**"` handler that logs and applies every event with `state.involves(event)`, plus an on-connect `resync`.
    - `idle` property (`state.idle`).
    - `resync() -> None`:
      - calls `GET /api/session/active`, `GET /api/experimental/job?status=running` and `GET /api/session/{id}/inbox`;
      - runs `state.reset(...)`, logs `resync`, then notifies waiters.
    - `messages() -> list[dict]`: `GET /api/session/{id}/message` → `data`, newest first.
    - `wait_idle(timeout=None, *, until: Literal["tree", "session"] = "tree") -> None`.
    - `prompt(text, *, model=None, wait=True, until="tree") -> Turn | None`.
    - `close() -> None`: unsubscribe, remove the on-connect callback, cancel spawned tasks.
  - Internal, used by later tasks: `_send(text, *, wake: bool, msg_id: str | None = None) -> str`, `_drive(before: set[str], until, *, raise_errors: bool) -> Turn`, `_spawn(coro)`, `_cond: asyncio.Condition`, and `new_message_id() -> str`, which returns `"msg_" + secrets.token_hex(12)`.

**Behaviour to pin:**
- **`prompt()`:**
  - If `not state.idle`, raise `SessionBusyError`.
  - Otherwise call `state.expect(msg_id, wake=True)` **before the first `await`**.
  - Then:
    1. set the model if one is given (`POST /model`);
    2. take the message ids before sending;
    3. reset the run outcome and the auto-continue attempt counter `self._attempts = 0`;
    4. `_send`: `POST /api/session/{id}/prompt {"id", "text", "delivery": "steer", "resume": True}`.
- **`_drive`:**
  - Waits until `state.idle` (or `state.session_idle` for `until="session"`), or the run's outcome is `failed` or `interrupted`.
  - Outcomes come from root `session.execution.failed` (error = the first `data.error` from `session.step.failed` or `session.execution.failed` since the run started) and `session.execution.interrupted` (error `{"type": "session.interrupted"}`).
  - On failure: log `turn` with `error=…`, raise `RunError`, or only log when `raise_errors=False`.
  - On success: `Turn.from_messages` on the messages not in `before`, log `turn` with `**turn.to_record()`, return it.
  - Leave a clearly named hook point for Task 6.
- **`wait=False`:** spawns `_drive(…, raise_errors=False)` and returns `None`.
- **HTTP errors:** an HTTP error from `_send` calls `state.forget(msg_id)` and re-raises.

- [ ] **Step 1: Delete the v1 files and rewrite `tests/conftest.py`**

`conftest.py` contents:
- `TEST_MODEL = os.environ.get("OPENCODE_TEST_MODEL", "openai/gpt-6.2-astra-fast")`
- `REASONING_MODEL = os.environ.get("OPENCODE_REASONING_MODEL", "openai/gpt-6.2-sol#high")`
- a `server` fixture: `OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)`, closed after the test.

- [ ] **Step 2: Write the failing unit tests in `tests/test_session_unit.py`**

The fake server:
- An async `httpx.MockTransport` handler (keep the v1 `FakeServer` shape: `requests`, `posts(path)`, `fail_posts`).
- It answers:
  - `/api/session` → `{"data": {"id": SID}}`;
  - `/model` → 204;
  - `/prompt` echoes `{"data": {"id": body["id"]}}`;
  - `/message` → `{"data": self.messages}`;
  - `/api/session/active` → `{"data": self.active}`;
  - `/api/experimental/job` → `{"data": self.jobs}`;
  - `/inbox` → `{"data": self.inbox}`.
- Fixture `fake` returns `(fake, server, session)`. The server is built with `OpencodeServer(http, EventBus(http), log_dir=tmp_path/"logs", model="openai/m")`.
- Events are fed with `await session._on_event({"type": t, "data": {"sessionID": SID, **data}})`.

```python
async def test_prompt_sends_steer_with_client_id_and_returns_turn(fake):
    srv, server, session = fake
    task = asyncio.create_task(session.prompt("hi"))
    await until(lambda: srv.posts(f"/api/session/{SID}/prompt"))
    [body] = srv.posts(f"/api/session/{SID}/prompt")
    assert body["id"].startswith("msg_") and body["text"] == "hi" and body["delivery"] == "steer" and body["resume"] is True
    srv.messages = [ASSISTANT("msg_a", "hello")]          # helper builds a v2 assistant message
    for e in run_events(body["id"]): await session._on_event(e)   # enqueued, started, delivered, succeeded
    turn = await task
    assert turn.text == "hello" and session.idle
    assert [r["kind"] for r in session.log.read()].count("turn") == 1

async def test_concurrent_prompt_raises_busy(fake):
    _, _, session = fake
    first = asyncio.create_task(session.prompt("a"))
    await asyncio.sleep(0)                                 # first is now suspended at its first await
    with pytest.raises(SessionBusyError):
        await session.prompt("b")
    first.cancel()

async def test_failed_run_raises_first_error(fake):
    # step.failed {error:{type:"provider.free-limit"}} then execution.failed {error:{type:"other"}}
    # -> RunError .error["type"] == "provider.free-limit"; log has turn with error

async def test_interrupted_run_raises(fake):
    # execution.interrupted -> RunError with .error == {"type": "session.interrupted"}

async def test_prompt_waits_for_background_jobs(fake):
    # started, job running, succeeded -> prompt still pending; enqueued msg_bg, job completed,
    # started, delivered msg_bg, succeeded -> prompt returns; with until="session" it returns at the first succeeded

async def test_resync_after_missed_end_releases_prompt(fake):
    # after started (no succeeded event), set srv.active = {} and call await session.resync() -> prompt returns

async def test_prompt_with_model_sets_model_first(fake):
    # prompt("x", model="openai/gpt-6.2-sol#high") -> POST /model {"model": {..., "variant": "high"}} before /prompt

async def test_child_events_are_logged_and_foreign_ones_are_not(fake):
    # session.created(parentID=SID) for ses_child, then an event from ses_child is logged; one from ses_other is not

async def test_send_http_error_forgets_message(fake):
    # fail_posts has the prompt path -> prompt raises httpx.HTTPStatusError and session.idle is True afterwards

async def test_server_session_sets_model_and_uses_basic_auth(tmp_path):
    # OpencodeServer(httpx.AsyncClient(auth=("opencode","pw"), transport=...), ...).session()
    # -> POST /api/session then POST /api/session/ses_x/model {"model": {"providerID":"openai","id":"m"}};
    #    each request carries an Authorization: Basic header
```

`until(pred)` is a small polling helper, as in `test_events.py`.

- [ ] **Step 3: Run them to verify they fail**

Run: `uv run pytest tests/test_session_unit.py -q`
Expected: FAIL. Errors import the new `Session` and `OpencodeServer` signatures, e.g. `TypeError` for the `queue` argument or a missing attribute `state`.

- [ ] **Step 4: Implement `server.py`, `session.py` and `__init__.py`**

`__init__.py` exports `OpencodeServer`, `Session`, `Turn`, `RunError`, `SessionBusyError` and `ModelRef`.

- [ ] **Step 5: Run the unit suite**

Run: `uv run pytest -m "not integration" -q`
Expected: all pass (Tasks 1–4).

- [ ] **Step 6: Write `tests/test_session_integration.py`**

```python
pytestmark = pytest.mark.integration
REASONING_PROMPT = ("Explain the difference between a monad and an applicative functor, and between Raft and "
                    "Paxos leader election. Reason carefully about the subtle points before answering; "
                    "a thorough answer is welcome.")

async def test_prompt_returns_text(server):
    session = await server.session()
    turn = await session.prompt("What is 17 * 23? Reply with only the number.")
    assert "391" in turn.text and turn.tokens["output"] > 0 and session.idle

async def test_reasoning_is_returned_and_logged(server):
    session = await server.session()
    turn = await session.prompt(REASONING_PROMPT, model=REASONING_MODEL)
    assert turn.tokens["reasoning"] > 0 and turn.reasoning != ""
    kinds = [r["event"]["type"] for r in session.log.read() if r["kind"] == "event"]
    assert any(k.startswith("session.reasoning.") for k in kinds)

async def test_long_run_exceeds_http_timeout(tmp_path):
    # start with http_timeout=2; prompt "Run `sleep 5; echo done` with your shell tool, then reply finished."
    # -> any(c["name"] == "shell" for c in turn.tool_calls); server log file exists and is non-empty
```

- [ ] **Step 7: Run the integration file**

Run: `uv run pytest tests/test_session_integration.py -m integration -v`
Expected: 3 passed. If the reasoning test fails on empty `turn.reasoning` while `tokens["reasoning"] > 0`, re-run once and record a ruling. Reasoning text is the model's choice, per the spec.

- [ ] **Step 8: Commit**

```bash
git add -A src tests pyproject.toml
git commit -m "feat(v2)!: server and session core on OpenCode 2 API; remove plugin and file queue"
```

---

### Task 5: inject and background jobs

**Files:**
- Modify: `src/opencode_client/session.py`
- Test: `tests/test_session_unit.py`; create `tests/test_inject_integration.py`

**Interfaces:**
- Consumes: Task 4 internals `_send`, `_drive`, `_spawn`, `state.expect/forget`.
- Produces:
  - `Session.inject(text: str, *, wake: bool = False) -> str` returns the message id.
  - `Session.background_jobs() -> list[dict]`.
  - `on_background(job: dict)` (sync or async) is spawned on `job.started`.

**Behaviour to pin:**
- **`inject()` request:**
  - Empty or whitespace text → `ValueError`.
  - Body: `POST /prompt {"id", "text", "delivery": "steer", "resume": wake}`, whatever the state. Verified: it is delivered after the current tool while running, and waits in the inbox when idle.
  - `state.expect(id, wake=wake)` runs before sending.
  - If `wake` and `state.idle` before sending, spawn `_drive(before, "tree", raise_errors=False)` so the run gets a `turn` record.
- **`inject()` logging:** `inject.queued {id, text, wake}`, then `inject.delivered {id}` on `inbox.delivered` for that id, exactly once.
- **`_send` retries:** on `httpx.TransportError` it retries up to 3 attempts with the **same id** and `0.2 * attempt` s backoff. HTTP status errors are not retried. On final failure it calls `state.forget(id)`, logs `inject.failed {id, error}` (for injects) and raises.
- **Background:** on `job.started` log `background.started {job}` and spawn `on_background(job)`. Callback errors are logged as `background.callback_error`, never raised. On `job.ended` log `background.ended {job}`.

- [ ] **Step 1: Write the failing unit tests**

```python
async def test_inject_while_running_steers_without_resume(fake):
    # after started: mid = await session.inject("price is 42") -> body {"delivery":"steer","resume":False,"id":mid}
    # inbox.delivered(mid) -> exactly one inject.delivered record with id == mid, even if the event repeats

async def test_inject_wake_when_idle_starts_tracked_run(fake):
    # idle: inject("go", wake=True) -> resume True; run events + succeeded -> a "turn" record appears

async def test_inject_rejects_empty_text(fake): ...  # "" and "  \n" -> ValueError, nothing posted

async def test_send_retries_with_same_id(fake):
    # handler raises httpx.ConnectError twice for /prompt, then succeeds -> 3 POSTs, all with the same "id"

async def test_failed_inject_does_not_leave_session_busy(fake):
    # ConnectError every time -> inject(wake=True) raises; session.idle is True; inject.failed logged

async def test_on_background_called_with_job_and_errors_logged(fake):
    # on_background that records the job, plus a second session whose callback raises;
    # job.updated running -> callback got the job; background_jobs() == [job]; raising callback -> background.callback_error
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_session_unit.py -q`
Expected: the new tests FAIL with `AttributeError: 'Session' object has no attribute 'inject'`.

- [ ] **Step 3: Implement `inject`, `background_jobs`, the retries and the background logging/callback**

- [ ] **Step 4: Run the unit suite**

Run: `uv run pytest -m "not integration" -q`
Expected: all pass.

- [ ] **Step 5: Write `tests/test_inject_integration.py`**

```python
STEER_PROMPT = ("Use your shell tool to run these commands one at a time, in separate tool calls: "
                "`sleep 4; echo step1`, then `sleep 4; echo step2`, then `sleep 4; echo step3`.")
BG_PROMPT = ("Start a background subagent (general agent, run it in the background) whose task is: "
             "'run `sleep 20; echo bg-done` with the shell tool and report the output'. "
             "While it runs, do not wait idly: tell me you started it.")

async def test_inject_mid_tool_reaches_model_before_next_action(server):
    # prompt(STEER_PROMPT, wait=False); wait for the first session.tool.called in the log;
    # inject("STOP. Do not run any more commands. Reply with exactly the word BANANA.");
    # await wait_idle(timeout=120); last assistant text contains "BANANA"; step3 never ran (no tool output "step3");
    # log has inject.delivered for the id

async def test_prompt_waits_for_background_and_inject_lands_in_parent(server):
    # on_background = lambda job: session.inject("The secret word is KIWI. When you report the background "
    #                                            "result, include the secret word.")
    # turn = await session.prompt(BG_PROMPT) (timeout via asyncio.wait_for 240s)
    # -> "bg-done" in turn.text and "KIWI" in turn.text; log order: background.started < background.ended,
    #    and inject.delivered comes after the parent's first session.execution.succeeded
```

- [ ] **Step 6: Run the integration file**

Run: `uv run pytest tests/test_inject_integration.py -m integration -v`
Expected: 2 passed.

- [ ] **Step 7: Commit**

```bash
git add src/opencode_client/session.py tests/test_session_unit.py tests/test_inject_integration.py
git commit -m "feat(v2): inject via native steering; background job callback; idempotent send retries"
```

---

### Task 6: Auto-continue

**Files:**
- Create: `src/opencode_client/autocontinue.py`
- Modify: `src/opencode_client/session.py`, `src/opencode_client/__init__.py` (export `AutoContinue`, `FileExists`)
- Test: create `tests/test_autocontinue.py` and `tests/test_autocontinue_integration.py`

**Interfaces:**
- Produces:
  - `AutoContinue(condition, message="Continue. The task is not finished yet.", max_attempts=3)` (dataclass). `condition: Callable[[Session], bool | Awaitable[bool]]` returns True when the work is done. `max_attempts < 1` → `ValueError`.
  - `FileExists(path: str | Path)`, callable as `(session) -> bool`. A relative path resolves against `session.server.directory`, or `Path.cwd()` when that is None.
- Consumes: the Task 4 `_drive` hook point; `_send(message, wake=True)`.

**Behaviour to pin:**
- **When the condition is checked:** in `_drive`, after a successful tree-idle (`until="tree"` only), when `auto_continue` is set.
- **Condition not met:**
  - If `session._attempts < max_attempts`: increment it, log `auto_continue {attempt, message}`, reset the run outcome, `_send(message, wake=True)`, and keep waiting in the same `_drive`.
  - Otherwise: `turn.completed = False`.
- **The returned `Turn`** covers every assistant message since `before`, including those from continue rounds.
- **Never** after a failure or interrupt (those raise before the hook).
- **Errors:** a condition that raises propagates out of `prompt()` after logging `auto_continue.error`.
- **Attempts** reset only in `prompt()`. Runs from `inject(wake=True)` share the counter.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_autocontinue.py — fixture fake_ac = tests.fakes.make_session(tmp_path, auto_continue=AutoContinue(cond, ...))
async def test_continues_until_condition_met(fake_ac):
    # condition is False twice, then True -> two extra /prompt POSTs whose text is the default message;
    # turn.completed is True; two auto_continue records with attempt 1 and 2

async def test_exhausted_returns_incomplete_turn(fake_ac):
    # condition always False, max_attempts=2 -> 2 continues, then turn.completed is False (no exception)

async def test_no_continue_after_failure(fake_ac):
    # execution.failed -> RunError; condition never called; no auto_continue record

async def test_condition_error_propagates(fake_ac): ...

def test_file_exists_relative_to_server_directory(tmp_path): ...
    # FileExists("DONE")(session-like stub with server.directory=tmp_path) is False, then True after touch

def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError): AutoContinue(lambda s: True, max_attempts=0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_autocontinue.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'opencode_client.autocontinue'`.

- [ ] **Step 3: Implement `autocontinue.py` and the `_drive` hook**

- [ ] **Step 4: Run the unit suite**

Run: `uv run pytest -m "not integration" -q`
Expected: all pass.

- [ ] **Step 5: Write `tests/test_autocontinue_integration.py`**

```python
async def test_auto_continue_until_done_file_exists(tmp_path):
    # session with auto_continue=AutoContinue(FileExists("DONE"),
    #   message="Continue: now create an empty file named DONE in the current directory with your shell tool.")
    # prompt("Create a file named step1.txt containing 'one' with your shell tool. Then stop and reply "
    #        "'waiting for confirmation'. Do not create any other files.")
    # -> (tmp_path/"DONE").exists(); turn.completed; 1 <= number of auto_continue records <= 3
```

- [ ] **Step 6: Run the integration file**

Run: `uv run pytest tests/test_autocontinue_integration.py -m integration -v`
Expected: 1 passed.

- [ ] **Step 7: Commit**

```bash
git add src/opencode_client tests
git commit -m "feat(v2): auto-continue until a condition (e.g. a DONE file) holds"
```

---

### Task 7: Permissions, fork, compact

**Files:**
- Modify: `src/opencode_client/session.py`
- Test: `tests/test_session_unit.py`; create `tests/test_fork_compact_integration.py`

**Interfaces:**
- Produces:
  - `Session.fork(before: str | None = None) -> Session`.
  - `Session.compact(*, timeout: float = 300) -> str` returns the summary text.
  - `on_permission(request: dict) -> "once" | "always" | "reject"` (sync or async).

**Behaviour to pin:**
- **Permissions:**
  - `permission.asked` for any tree session is answered in a spawned task.
  - Decision: the callback result, `"reject"` by default, and `"reject"` if the callback raises or returns anything else.
  - Reply: `POST /api/session/{data.sessionID}/permission/{data.id}/reply {"decision"}`.
  - Log `permission {request, decision, error?, status}`. A failed reply logs `error` and does not raise.
- **`fork()`:**
  - If `not idle`, raise `SessionBusyError`.
  - Request: `POST /api/session/{id}/fork`, with `{"before": before}` only when given → `data.id`.
  - The child is a new `Session` with the same callbacks and `auto_continue`; resync it.
  - Log `fork {parent, child, before}` in both sessions.
- **`compact()`:**
  - If not idle, raise `SessionBusyError`.
  - Request: `POST /api/session/{id}/compact {"delivery": "queue"}`.
  - Wait for root `session.compaction.ended` (return `data.text`) or `.failed` (raise `RunError(data.get("error") or data)`). Otherwise raise `TimeoutError` after `timeout`.
  - Then `wait_idle(until="session")`, log `compact {text, tokens}`, return the text.

- [ ] **Step 1: Write the failing unit tests**

```python
async def test_permission_default_rejects(fake): ...           # reply body {"decision": "reject"} at the v2 path
async def test_permission_callback_once_for_child_session(fake): ...  # child via session.created; reply goes to the child's path
async def test_permission_callback_error_rejects(fake): ...    # callback raises / returns "maybe" -> "reject", error logged
async def test_permission_reply_failure_is_logged(fake): ...   # reply path in fail_posts -> permission record has error; no exception escapes
async def test_fork_passes_before_and_logs_both(fake): ...     # fork("msg_x") -> body {"before": "msg_x"}; child.id from data.id
async def test_fork_and_compact_refuse_while_busy(fake): ...   # after execution.started -> SessionBusyError for both
async def test_compact_returns_summary(fake): ...              # compaction.ended {text:"## Objective…"} + succeeded -> returns text
async def test_compact_failure_raises(fake): ...               # compaction.failed {error:{type:"x"}} -> RunError
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_session_unit.py -q`
Expected: the new tests FAIL (`AttributeError` for `fork`/`compact`; no reply posted for permissions).

- [ ] **Step 3: Implement permissions, `fork` and `compact`**

- [ ] **Step 4: Run the unit suite**

Run: `uv run pytest -m "not integration" -q`
Expected: all pass.

- [ ] **Step 5: Write `tests/test_fork_compact_integration.py`**

```python
async def test_fork_branches_history(server):
    # "Remember the number 41. Reply with only: OK" -> fork -> child answers 41; parent message count unchanged
async def test_compact_keeps_facts(server):
    # remember 41, name a colour, text = await compact() -> text non-empty; "compact" log record; next prompt recalls 41
```

- [ ] **Step 6: Run the integration file**

Run: `uv run pytest tests/test_fork_compact_integration.py -m integration -v`
Expected: 2 passed.

- [ ] **Step 7: Commit**

```bash
git add src/opencode_client/session.py tests/test_session_unit.py tests/test_fork_compact_integration.py
git commit -m "feat(v2): permission replies, fork and compact on the v2 API"
```

---

### Task 8: Example and full run

**Files:**
- Modify: `main.py`

**Interfaces:**
- Consumes the whole public API: `OpencodeServer.start`, `server.session(on_background=…, auto_continue=…)`, `prompt`, `inject`, `fork`, `compact`, `RunError`.

- [ ] **Step 1: Rewrite `main.py`**

- It uses env `OPENCODE_MODEL` (default `openai/gpt-6.2-astra-fast`) and `OPENCODE_REASONING_MODEL` for the thinking demo.
- It demonstrates, in order: prompt with thinking, a mid-run `inject`, an inject from `on_background`, auto-continue with `FileExists`, fork, and compact.
- It runs in a temporary directory (`tempfile.mkdtemp()`), so the agent never touches the repo.

- [ ] **Step 2: Run the example**

Run: `uv run python main.py`
Expected: it prints an answer, a thinking excerpt (or "(model exposed none)"), the post-injection reply, the background reply that mentions the injected word, `auto-continue: done=True`, the branch summary and the compaction summary, then exits 0.

- [ ] **Step 3: Run the full suite**

Run: `uv run pytest -q`
Expected: every unit and integration test passes.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "docs(v2): example covering all seven features"
```
