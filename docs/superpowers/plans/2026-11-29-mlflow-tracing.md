# opencode Python client — live MLflow tracing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stream every run of a traced session into MLflow while it happens: run, model steps, tool calls, subagents, injection and auto-continue markers, with token/cost totals.

**Architecture:** `SessionLog` gets an optional sink. A pure `TraceBuilder` (one per session) turns log records (events plus client records) into span operations on a small `SpanBackend` protocol. `MlflowTracer` implements that protocol with `mlflow-tracing`. Unit tests use an in-memory fake backend. `OpencodeServer(tracer=...)` wires a builder into every session.

**Tech Stack:** Python ≥3.12, asyncio, httpx, pytest + pytest-asyncio, uv; `mlflow-tracing` 3.18 (optional extra); local MLflow server from `infra/mlflow` (http://localhost:5000).

**Spec:** `docs/superpowers/specs/2026-11-29-mlflow-tracing-design.md` (builds on `docs/superpowers/specs/2026-11-28-opencode-v2-migration-design.md`).

## Global Constraints

- Branch `feat/mlflow-tracing` (from `feat/opencode-v2`). Never commit `infra/mlflow/.env`.
- Runtime dependency stays `httpx>=0.27` only. Extra `mlflow = ["mlflow-tracing>=3.18"]`; dev extra adds `mlflow-tracing>=3.18`. Import mlflow only inside `mlflow_tracer.py`, lazily.
- Tracing must never break or change a run: sink exceptions are caught and written to the JSONL file as `tracer.error`.
- Span types are MLflow's strings: `"AGENT"`, `"LLM"`, `"TOOL"`.
- Trace metadata key `mlflow.trace.session` = session id. Step attributes `mlflow.chat.tokenUsage` = `{input_tokens, output_tokens, total_tokens}` and `mlflow.llm.cost` = `{total_cost}`. Fork tag `opencode.fork_of`. Other attributes are `opencode.*`.
- Times: event records use `event["created"]` (ms) → ns; `session.step.started` uses `data["started"]` when present; job spans use `info.time.started` / `info.time.completed`; client records use the record's ISO `ts`.
- Markers: `pytest.mark.integration` (ChatGPT login, mind the quota: run an integration file only in the step that names it), `pytest.mark.mlflow` (needs the local MLflow server at env `MLFLOW_TRACKING_URI`, default `http://localhost:5000`).
- Unit test command: `uv run pytest -m "not integration and not mlflow" -q`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Events out of the usual order or for unknown ids** (`tool.success` with no `tool.called`, `step.ended` for an unseen step, a job ending that never started, any event outside a run). Expected: no exception, no orphan span, the run's trace still ends. → Task 2, `test_unknown_ids_are_ignored`; Task 3, `test_unknown_job_end_is_ignored`.
2. **The same event applied twice** (resync replays buffered events; a reconnect can resend). Expected: no duplicate step/tool/subagent spans. → Task 2, `test_repeated_start_events_do_not_duplicate_spans`.
3. **The backend raising mid-run** (MLflow down, bad attribute). Expected: the run completes normally, `prompt()` returns its Turn, a `tracer.error` record is written. → Task 1, `test_sink_error_is_logged_not_raised`; Task 4, `test_backend_failure_does_not_break_prompt`.
4. **Non-primitive values in span event attributes** (inject text is fine, but `attempt` is int and future fields may be dicts). Expected: MLflow accepts them (OTel event attributes must be primitives) → `MlflowTracer` stringifies non-primitives. → Task 4, `test_mlflow_roundtrip` (marker `mlflow`).
5. **Two traced sessions on one server at once.** Expected: two traces, each with its own `mlflow.trace.session`, no spans crossing. → Task 4, `test_two_sessions_trace_separately`.

---

## File structure

| File | Responsibility |
|---|---|
| `src/opencode_client/log.py` (modify) | `SessionLog(path, sink=None)`; sink errors → `tracer.error` |
| `src/opencode_client/session.py` (modify) | new records `run.started`, `closed`, `turn` on timeout/any failure, `compact {error}`; attach `TraceBuilder` |
| `src/opencode_client/tracing.py` (new) | `SpanBackend` protocol, `TraceBuilder` |
| `src/opencode_client/mlflow_tracer.py` (new) | `MlflowTracer` (SpanBackend on mlflow-tracing) |
| `src/opencode_client/server.py` (modify) | `tracer=` on `__init__`/`start`/`connect`; flush on `close()` |
| `src/opencode_client/__init__.py` (modify) | export `MlflowTracer`, `TraceBuilder` |
| `pyproject.toml` (modify) | extra `mlflow`, dev dep, marker `mlflow` |
| `tests/fakes.py` (modify) | `FakeBackend`, `rec()` record helper |
| `tests/test_log.py`, `tests/test_session_unit.py` (modify) | Task 1 tests |
| `tests/test_tracing.py` (new) | TraceBuilder unit tests (Tasks 2–3) |
| `tests/test_tracing_session.py` (new) | wiring unit tests (Task 4) |
| `tests/test_mlflow_tracer.py` (new) | `mlflow` marker round-trip (Task 4) |
| `tests/test_tracing_integration.py` (new) | live prompt + subagent → trace (Task 5) |
| `main.py` (modify) | optional tracer via `MLFLOW_TRACKING_URI` |

---

### Task 1: Log sink and the records a trace needs

**Files:**
- Modify: `src/opencode_client/log.py`, `src/opencode_client/session.py`
- Test: `tests/test_log.py`, `tests/test_session_unit.py`

**Interfaces:**
- Produces: `SessionLog(path: Path, sink: Callable[[dict], None] | None = None)`; `write(kind, **fields) -> dict` returns the record it wrote. Record kinds later tasks consume:
  - `run.started {origin: "prompt"|"inject"|"compact", id: str | None, text: str | None}`
  - `turn {...Turn.to_record()}` or `turn {error: {type, message?}}`: written after **every** `run.started` with origin prompt/inject, including timeout (`client.timeout`), send failure and any non-RunError failure (`client.error`, message `repr(e)`), unless the session is closed first.
  - `compact {text, tokens}` or `compact {error}`: written after every `run.started` with origin compact.
  - `closed {reason: str}`: once, from `Session.close()` or `Session._fail(exc)` (reason `str(exc)`), whichever comes first.

- [ ] **Step 1: Write the failing tests**

In `tests/test_log.py`:
```python
def test_sink_receives_each_record(tmp_path):
    seen = []
    log = SessionLog(tmp_path / "s.jsonl", sink=seen.append)
    rec = log.write("turn", text="hi")
    assert seen == [rec] and rec["kind"] == "turn" and log.read() == [rec]

def test_sink_error_is_logged_not_raised(tmp_path):
    def boom(record): raise ValueError("bad")
    log = SessionLog(tmp_path / "s.jsonl", sink=boom)
    log.write("turn", text="hi")
    kinds = [r["kind"] for r in log.read()]
    assert kinds == ["turn", "tracer.error"]
    assert "bad" in log.read()[1]["error"] and log.read()[1]["record_kind"] == "turn"
```
In `tests/test_session_unit.py` (use the existing helpers `start_prompt`, `feed`, `run_events`, `kinds`):
```python
async def test_prompt_writes_run_started_before_turn(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session, "hello")
    await feed(session, *run_events(mid)); await asyncio.wait_for(task, 2)
    recs = session.log.read()
    started = [r for r in recs if r["kind"] == "run.started"]
    assert started == [dict(started[0], origin="prompt", id=mid, text="hello")]
    assert kinds(session).index("run.started") < kinds(session).index("turn")

async def test_prompt_timeout_writes_turn_error(fake):
    srv, _, session = fake
    with pytest.raises(TimeoutError):
        await session.prompt("hi", timeout=0.1)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "client.timeout"

async def test_non_run_error_under_prompt_writes_turn_error(fake):
    srv, _, session = fake
    task, mid = await start_prompt(srv, session)
    srv.fail_gets = {f"/api/session/{SID}/message"}  # the history read inside _drive now gets a 500
    await feed(session, *run_events(mid))
    with pytest.raises(httpx.HTTPStatusError):
        await asyncio.wait_for(task, 2)
    [turn] = [r for r in session.log.read() if r["kind"] == "turn"]
    assert turn["error"]["type"] == "client.error"

async def test_failed_send_writes_turn_error(fake):
    srv, _, session = fake
    srv.fail_posts.add(PROMPT)
    with pytest.raises(httpx.HTTPStatusError):
        await session.prompt("hi")
    assert kinds(session)[-2:] == ["run.started", "turn"]

async def test_inject_wake_on_idle_writes_run_started(fake):
    srv, _, session = fake
    mid = await session.inject("fyi", wake=True)
    [r] = [r for r in session.log.read() if r["kind"] == "run.started"]
    assert (r["origin"], r["id"], r["text"]) == ("inject", mid, "fyi")

async def test_compact_failure_writes_compact_error(fake):
    srv, _, session = fake
    task = asyncio.create_task(session.compact(timeout=2))
    await until(lambda: srv.posts(f"/api/session/{SID}/compact"))
    await feed(session, ev("session.compaction.failed", error={"type": "provider.quota", "message": "limit"}))
    with pytest.raises(RunError):
        await task
    assert [r["origin"] for r in session.log.read() if r["kind"] == "run.started"] == ["compact"]
    [c] = [r for r in session.log.read() if r["kind"] == "compact"]
    assert c["error"]["type"] == "provider.quota"

async def test_close_writes_closed_once(fake):
    _, _, session = fake
    await session._fail(RuntimeError("server gone"))
    session.close()
    closed = [r for r in session.log.read() if r["kind"] == "closed"]
    assert len(closed) == 1 and closed[0]["reason"] == "server gone"
```
Add `fail_gets: set[str]` to `FakeServer` (GET paths answered with 500, checked before the routing), the GET twin of `fail_posts`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_log.py tests/test_session_unit.py -q`
Expected: the 9 new tests FAIL (`sink` unexpected keyword, no `run.started`/`closed` records, no turn on timeout).

- [ ] **Step 3: Implement**

- `SessionLog.write` builds the record, appends it to the file, then calls the sink inside `try/except Exception as e`, on error appending `{"kind": "tracer.error", "record_kind": kind, "error": repr(e)}` to the file only (never back through the sink). Returns the record.
- `Session.prompt`: write `run.started` immediately before `_send`; if `_send` (or anything after `run.started`) raises, write `turn {error: client.error}` before re-raising. Wrap `asyncio.wait_for(self._drive(...), timeout)` so `TimeoutError` writes `turn {error: {"type": "client.timeout"}}` and re-raises.
- `Session._drive`: write `turn {error: client.error}` for any non-RunError exception **before** the `raise_errors` check (today it is written only when not raising).
- `Session.inject`: when `start_run`, write `run.started {origin: "inject"}` before `_send`; on failure also write `turn {error: client.error}` (after the existing `inject.failed`).
- `Session.compact`: write `run.started {origin: "compact", id: None, text: None}` before the POST; on any exception write `compact {error}` (RunError → its `.error`, else `{"type": "client.error", "message": repr(e)}`) and re-raise.
- `Session.close()` and `Session._fail()`: write `closed {reason}` only when `_fatal` was still None (that is the "once").

- [ ] **Step 4: Run them to verify they pass, then the unit suite**

Run: `uv run pytest -m "not integration and not mlflow" -q`
Expected: all pass (72 existing + 9 new).

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/log.py src/opencode_client/session.py tests/test_log.py tests/test_session_unit.py tests/fakes.py
git commit -m "feat: log sink and run.started/closed records; turn record on every run end"
```

---

### Task 2: TraceBuilder — runs, steps, tools, markers

**Files:**
- Create: `src/opencode_client/tracing.py`, `tests/test_tracing.py`
- Modify: `tests/fakes.py`

**Interfaces:**
- Consumes: the record kinds from Task 1, plus `event` records (`{"kind": "event", "event": {...}}`) and the existing `inject.queued {id, text, wake}`, `inject.delivered {id}`, `auto_continue {attempt, message}`, `fork {parent, child, before}`.
- Produces (in `tracing.py`):
```python
class SpanBackend(Protocol):
    def start_span(self, name: str, *, span_type: str, parent: Any | None, start_ns: int,
                   inputs: Any = None, attributes: dict | None = None,
                   metadata: dict | None = None, tags: dict | None = None) -> Any: ...
    def end_span(self, span: Any, *, end_ns: int, outputs: Any = None,
                 attributes: dict | None = None, error: str | None = None) -> None: ...
    def add_event(self, span: Any, name: str, *, time_ns: int, attributes: dict) -> None: ...
    def flush(self) -> None: ...

class TraceBuilder:
    def __init__(self, session_id: str, backend: SpanBackend) -> None: ...
    def record(self, record: dict) -> None: ...   # the SessionLog sink
```
- `tests/fakes.py` produces `FakeBackend` (implements `SpanBackend`; `spans: list[dict]` with keys `id, name, type, parent` (parent's id or None)`, start, inputs, attributes, metadata, tags, end, outputs, error, events`; `named(name) -> list[dict]`; `flushed: int`) and `rec(kind, ts="2026-11-29T10:00:00+00:00", **fields) -> dict` plus `erec(type_, sid=SID, created=1000, **data) -> dict` that wraps `ev(...)` with `"created"` into an `event` record.

Rules (from the spec): one run span at a time; markers attach to the run span; records with no run are ignored; `turn`/`compact` end the run after ending anything still open under it with error `"unfinished"`; `closed` ends everything with error = reason; `run.started` while a run is open first ends it with error `"superseded"`. Tool spans start at `tool.called` (with `start_ns` from the stored `tool.input.started` time and the tool name from it) or, if `called` never came, at `success`/`failed`. Start events for an id already open are no-ops.

- [ ] **Step 1: Write the failing tests** (`tests/test_tracing.py`, each builds `fb = FakeBackend(); tb = TraceBuilder(SID, fb)` and feeds records with `tb.record(...)`):

```python
def test_prompt_run_is_a_root_agent_span():
    # run.started(prompt, text "hi") then turn(text "hello", completed True)
    [run] = fb.named("prompt")
    assert run["type"] == "AGENT" and run["parent"] is None and run["inputs"] == {"text": "hi"}
    assert run["metadata"] == {"mlflow.trace.session": SID}
    assert run["outputs"] == {"text": "hello", "completed": True} and run["error"] is None and run["end"]

def test_failed_turn_marks_run_error():
    # turn(error={"type": "provider.quota", "message": "limit"}) -> run["error"] == "limit"
    # turn(error={"type": "session.interrupted"}) -> run["error"] == "session.interrupted"

def test_step_span_has_reasoning_text_tokens_and_cost():
    # step.started(assistantMessageID m1, model {id: "gpt-x"}, agent "build", started=1000)
    # reasoning.ended(m1, text "think"), text.ended(m1, text "a"), text.ended(m1, text "b")
    # step.ended(m1, finish "stop", tokens {input 10, output 5, reasoning 2, cache {...}}, cost 0.5, created 3000)
    [step] = fb.named("gpt-x")
    assert step["type"] == "LLM" and step["parent"] == run_id and step["start"] == 1000 * 10**6
    assert step["outputs"] == {"reasoning": "think", "text": "a\nb"} and step["end"] == 3000 * 10**6
    assert step["attributes"]["mlflow.chat.tokenUsage"] == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert step["attributes"]["mlflow.llm.cost"] == {"total_cost": 0.5}
    assert step["attributes"]["opencode.finish"] == "stop"

def test_failed_step_is_error():   # step.failed(m1, error {"type": "x", "message": "boom"}) -> step["error"] == "boom"

def test_tool_span_nests_under_its_step_with_input_and_output():
    # tool.input.started(m1, id c1, name "shell", created 1500); tool.called(m1, c1, input {"command": "ls"}, created 1600)
    # tool.success(m1, c1, content [{"type": "text", "text": "out"}], metadata {"exit": 0}, created 1700)
    [tool] = fb.named("shell")
    assert tool["type"] == "TOOL" and tool["parent"] == step_id and tool["start"] == 1500 * 10**6
    assert tool["inputs"] == {"command": "ls"}
    assert tool["outputs"] == {"content": [{"type": "text", "text": "out"}], "metadata": {"exit": 0}}

def test_failed_tool_is_error():   # tool.failed(m1, c1, error {"message": "denied"}) -> tool["error"] == "denied"

def test_markers_are_events_on_the_run():
    # inject.queued(id i1, text "fyi", wake False), inject.delivered(id i1), auto_continue(attempt 1, message "go")
    assert [e["name"] for e in run["events"]] == ["inject.queued", "inject.delivered", "auto_continue"]
    assert run["events"][0]["attributes"] == {"id": "i1", "text": "fyi", "wake": False}

def test_records_outside_a_run_are_ignored():   # inject.queued + step events with no run.started -> fb.spans == []

def test_turn_ends_open_children_as_unfinished():
    # step.started + tool.called, no ends, then turn -> tool and step error == "unfinished", both end before run

def test_closed_ends_everything_with_reason():   # closed(reason "session closed") -> run and step error == "session closed"

def test_new_run_supersedes_an_open_one():   # run.started twice -> first run error == "superseded", second open

def test_compact_run():
    # run.started(compact) then compact(text "summary", tokens {...}) -> span "compact", outputs {"text": "summary", "tokens": {...}}
    # compact(error {"type": "provider.quota", "message": "limit"}) -> error "limit"

def test_fork_tags_later_runs():
    # fork(parent "ses_p", child SID) then run.started -> run["tags"] == {"opencode.fork_of": "ses_p"}
    # fork(parent SID, child "ses_c") (we are the parent) -> no tag

def test_unknown_ids_are_ignored():
    # inside a run: step.ended for "m9", tool.success for "c9", text.ended for "m9" -> no new spans, no exception; turn still ends run

def test_repeated_start_events_do_not_duplicate_spans():
    # step.started(m1) twice, tool.called(c1) twice -> one "gpt-x" span, one "shell" span
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_tracing.py -q`
Expected: collection error / FAIL (`opencode_client.tracing` does not exist).

- [ ] **Step 3: Implement `SpanBackend` and `TraceBuilder` in `src/opencode_client/tracing.py`** (and `FakeBackend`, `rec`, `erec` in `tests/fakes.py`).

Keep per-run state in the builder: run span; open steps by `assistantMessageID` (span, session id, reasoning list, text list); open tools by call id (span or pending `{name, start_ns, input}`, extra attributes); all open child spans in start order so `turn`/`closed` can end them innermost-first. Text joins with `"\n"`. Run outputs from `turn`: `{"text", "completed"}`; attributes `opencode.tokens`, `opencode.cost` when present. Error text: `error.get("message") or error.get("type")`.

- [ ] **Step 4: Run them to verify they pass, then the unit suite**

Run: `uv run pytest -m "not integration and not mlflow" -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/tracing.py tests/test_tracing.py tests/fakes.py
git commit -m "feat: TraceBuilder turns session records into run/step/tool spans"
```

---

### Task 3: TraceBuilder — subagents

**Files:**
- Modify: `src/opencode_client/tracing.py`, `tests/test_tracing.py`

**Interfaces:**
- Consumes: `experimental.job.updated` events (`data.info`: `kind, id, sessionID, status, time{started, completed?}, childSessionID, agent, description`), the parent's `subagent` tool call (`tool.called` input `{agent, description, prompt}`; `tool.progress` `metadata.sessionID` = child session), and child-session step/tool/text events (they arrive in the root session's log).
- Produces: no new public names. Behaviour:
  - `kind == "subagent"`, `status == "running"`, unseen job id → AGENT span `"subagent: <description>"`, parent = run span if `info.sessionID` is the builder's session, else the open subagent span of `info.sessionID` (fallback: run). Inputs `{"agent", "prompt"}` from the launching call (matched by child session via `tool.progress`), fallback `{"agent": info.agent}`. Attributes `opencode.child_session`, `opencode.job_id`, `opencode.agent`. Start `info.time.started`.
  - Same job id, status ≠ running → end it; outputs `{"text": <child's last text.ended>}`; error `None` if `completed`, else `f"subagent {status}"`. End `info.time.completed` or the event's `created`.
  - Steps whose `sessionID` is a child → parent = that child's open subagent span (fallback: run).
  - `tool.progress` with `metadata.sessionID` → `opencode.child_session` attribute on that tool span (applied at its end).
  - Other job kinds are ignored.

- [ ] **Step 1: Write the failing tests** (in `tests/test_tracing.py`; a helper `subagent_launch(tb, call="c1", child="ses_child", prompt="do it")` feeds the parent step + `subagent` tool.input.started/called/progress/success, and `job_rec(status, jid="job_1", child="ses_child", sid=SID, started=2000, completed=None)` builds the job event record):

```python
def test_subagent_job_is_an_agent_span_with_its_steps():
    # run, subagent_launch, job running, child step.started(sid "ses_child", m_c, model gpt-x) ... text.ended "built" ... step.ended, job completed
    [sub] = fb.named("subagent: bg")
    assert sub["type"] == "AGENT" and sub["parent"] == run_id
    assert sub["inputs"] == {"agent": "general", "prompt": "do it"}
    assert sub["attributes"]["opencode.child_session"] == "ses_child" and sub["attributes"]["opencode.job_id"] == "job_1"
    assert sub["outputs"] == {"text": "built"} and sub["error"] is None
    child_steps = [s for s in fb.spans if s["type"] == "LLM" and s["parent"] == sub["id"]]
    assert len(child_steps) == 1 and "mlflow.chat.tokenUsage" in child_steps[0]["attributes"]

def test_subagent_tool_call_carries_child_session():
    [tool] = fb.named("subagent")
    assert tool["attributes"]["opencode.child_session"] == "ses_child" and tool["parent"] == parent_step_id

def test_follow_up_round_is_a_second_span():
    # job_1 running→completed, then job_2 (same child) running→completed -> two "subagent: bg" spans, job ids job_1/job_2

def test_nested_subagent_nests_under_its_parent_subagent():
    # job_1 (sid SID, child ses_child) running; job_2 (sid "ses_child", child "ses_grand") running
    [outer, inner] = fb.named("subagent: bg")  # order of start
    assert inner["parent"] == outer["id"]

def test_failed_subagent_is_error_but_run_is_not():
    # job_1 running then status "failed"; then turn success
    assert sub["error"] == "subagent failed" and run["error"] is None

def test_unknown_job_end_is_ignored():   # job "job_9" completed with no running -> no span, no exception

def test_shell_jobs_are_ignored():   # job info kind "shell" running/completed -> no AGENT span

def test_turn_ends_running_subagent_as_unfinished():   # job running, then turn -> sub error "unfinished"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_tracing.py -q`
Expected: the 8 new tests FAIL (no subagent spans).

- [ ] **Step 3: Implement the subagent rules in `TraceBuilder`.**

- [ ] **Step 4: Run them to verify they pass, then the unit suite**

Run: `uv run pytest -m "not integration and not mlflow" -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/opencode_client/tracing.py tests/test_tracing.py
git commit -m "feat: trace subagents (rounds, nesting, failures) inside the parent run"
```

---

### Task 4: MlflowTracer and wiring

**Files:**
- Create: `src/opencode_client/mlflow_tracer.py`, `tests/test_tracing_session.py`, `tests/test_mlflow_tracer.py`
- Modify: `src/opencode_client/server.py`, `src/opencode_client/session.py`, `src/opencode_client/__init__.py`, `pyproject.toml`

**Interfaces:**
- Consumes: `SpanBackend`, `TraceBuilder` (Task 2), `SessionLog(sink=)` (Task 1).
- Produces:
  - `MlflowTracer(tracking_uri: str, experiment: str = "opencode")`, implements `SpanBackend`; `experiment_id: str`; `trace_ids: list[str]` (appended for every root span it starts). Constructor raises `RuntimeError("install opencode-client[mlflow]")` if mlflow is missing; `mlflow.set_experiment` errors propagate.
  - `OpencodeServer(..., tracer: SpanBackend | None = None)`, same keyword on `start()` and `connect()`; attribute `server.tracer`.
  - `Session.tracer: TraceBuilder | None`, the sink of `Session.log`.
  - `server.close()` calls `tracer.flush()` via `asyncio.to_thread` after closing sessions; a flush exception is swallowed (warning via `logging`).

- [ ] **Step 1: Write the failing tests**

`tests/test_tracing_session.py` (unit; `make_session` gains a `tracer=` keyword passed to `OpencodeServer`):
```python
async def test_traced_prompt_produces_a_finished_trace(tmp_path):
    fb = FakeBackend()
    srv, server, session = make_session(tmp_path, tracer=fb)
    task, mid = await start_prompt(srv, session, "hi")   # move start_prompt into fakes.py
    srv.messages = [ASSISTANT("msg_a", "hello")]
    await feed(session, *run_events(mid)); await asyncio.wait_for(task, 2)
    [run] = fb.named("prompt")
    assert run["end"] and run["outputs"]["text"] == "hello"

async def test_backend_failure_does_not_break_prompt(tmp_path):
    class Boom(FakeBackend):
        def start_span(self, *a, **k): raise ConnectionError("mlflow down")
    srv, server, session = make_session(tmp_path, tracer=Boom())
    task, mid = await start_prompt(srv, session)
    await feed(session, *run_events(mid))
    assert (await asyncio.wait_for(task, 2)).completed
    assert "tracer.error" in kinds(session)

async def test_two_sessions_trace_separately(tmp_path):
    # two Session objects (SID and "ses_two") on one server with one FakeBackend;
    # for each: session.log.write("run.started", origin="prompt", id="m", text="x"); session.log.write("turn", text="y", completed=True)
    assert {r["metadata"]["mlflow.trace.session"] for r in fb.named("prompt")} == {SID, "ses_two"}

async def test_close_flushes_tracer(tmp_path):
    fb = FakeBackend(); _, server, _ = make_session(tmp_path, tracer=fb)
    await server.close()
    assert fb.flushed == 1

def test_untraced_session_has_no_tracer(tmp_path):
    _, _, session = make_session(tmp_path)
    assert session.tracer is None
```
`tests/test_mlflow_tracer.py` (`pytestmark = pytest.mark.mlflow`; uses experiment `"opencode-tests"`):
```python
def test_mlflow_roundtrip():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    tracer = MlflowTracer(uri, experiment="opencode-tests")
    tb = TraceBuilder("ses_mlflow_test", tracer)
    # feed: run.started, parent step with tokens (10/5, cost 0.5), subagent launch + job running,
    # child step with tokens (20/10, cost 0.25), job completed, auto_continue(attempt=1, message="go"),
    # inject.queued(id, text, wake=False), turn(text "done", completed True)
    tracer.flush()
    info = httpx.get(f"{uri}/api/3.0/mlflow/traces/{tracer.trace_ids[-1]}").json()["trace"]["trace_info"]
    assert info["state"] == "OK" and info["trace_metadata"]["mlflow.trace.session"] == "ses_mlflow_test"
    assert json.loads(info["trace_metadata"]["mlflow.trace.tokenUsage"])["total_tokens"] == 45
    assert json.loads(info["trace_metadata"]["mlflow.trace.cost"])["total_cost"] == pytest.approx(0.75)
    trace = mlflow.get_trace(tracer.trace_ids[-1])   # span tree
    names = {s.name: s for s in trace.data.spans}
    assert names["subagent: bg"].parent_id == names["prompt"].span_id
    assert any(s.parent_id == names["subagent: bg"].span_id for s in trace.data.spans)
    assert [e.name for e in names["prompt"].events] == ["auto_continue", "inject.queued"]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_tracing_session.py tests/test_mlflow_tracer.py -q`
Expected: FAIL (`tracer` keyword unknown, `opencode_client.mlflow_tracer` missing).

- [ ] **Step 3: Implement**

- `pyproject.toml`: `[project.optional-dependencies] mlflow = ["mlflow-tracing>=3.18"]`, add `"mlflow-tracing>=3.18"` to `dev`; marker `"mlflow: needs the local MLflow server"`. Run `uv sync --extra dev`.
- `MlflowTracer`: `mlflow.set_tracking_uri`, `mlflow.set_experiment(experiment).experiment_id`. `start_span` → `mlflow.start_span_no_context(name, span_type=..., parent_span=parent, inputs=..., attributes=..., metadata=..., tags=..., experiment_id=self.experiment_id, start_time_ns=start_ns)`; record `span.trace_id` when `parent is None`. `end_span` → `span.end(outputs=..., attributes=..., status=SpanStatus(SpanStatusCode.ERROR, error) if error else "OK", end_time_ns=end_ns)`. `add_event` → `span.add_event(SpanEvent(name, timestamp=time_ns, attributes={k: v if isinstance(v, (str, bool, int, float)) else json.dumps(v, default=str)}))`. `flush` → `mlflow.flush_trace_async_logging()`.
- Server/Session wiring as in Interfaces. `__init__.py` exports `MlflowTracer` and `TraceBuilder` (mlflow is still only imported inside `MlflowTracer.__init__`).

- [ ] **Step 4: Run them to verify they pass, then the unit suite**

Run: `uv run pytest tests/test_tracing_session.py tests/test_mlflow_tracer.py -q && uv run pytest -m "not integration and not mlflow" -q`
Expected: all pass (MLflow stack must be up: `docker compose -f infra/mlflow/docker-compose.yml ps` shows `mlflow` healthy).

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/opencode_client/mlflow_tracer.py src/opencode_client/server.py src/opencode_client/session.py src/opencode_client/__init__.py tests/test_tracing_session.py tests/test_mlflow_tracer.py tests/fakes.py tests/test_session_unit.py
git commit -m "feat: MlflowTracer backend; servers trace every session when given a tracer"
```

---

### Task 5: Live trace of a real run with a subagent; example

**Files:**
- Create: `tests/test_tracing_integration.py`
- Modify: `main.py`

**Interfaces:**
- Consumes: `OpencodeServer.start(..., tracer=)`, `MlflowTracer.trace_ids`.

- [ ] **Step 1: Write the test** (`pytestmark = [pytest.mark.integration, pytest.mark.mlflow]`)

```python
async def test_live_run_with_subagent_is_traced(tmp_path):
    tracer = MlflowTracer(URI, experiment="opencode-tests")
    async with await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs",
                                          model=TEST_MODEL, tracer=tracer) as server:
        session = await server.session()
        await session.prompt("Start a background subagent (general agent) that runs `echo built` with the shell "
                             "tool and reports the output. When it is done, tell me what it printed.")
    trace = mlflow.get_trace(tracer.trace_ids[-1])
    spans = trace.data.spans
    root = next(s for s in spans if s.parent_id is None)
    sub = next(s for s in spans if s.name.startswith("subagent: "))
    assert root.name == "prompt" and trace.info.state == "OK"
    assert trace.info.trace_metadata["mlflow.trace.session"] == session.id
    assert any(s.span_type == "TOOL" and s.name == "subagent" for s in spans)
    assert any(s.span_type == "LLM" and s.parent_id == sub.span_id for s in spans)
    assert json.loads(trace.info.trace_metadata["mlflow.trace.tokenUsage"])["total_tokens"] > 0
```

- [ ] **Step 2: Run it**

Run: `uv run pytest tests/test_tracing_integration.py -q`
Expected: PASS. If ChatGPT returns `provider.quota`, record it in the ledger as blocked (not a code failure) and continue.

- [ ] **Step 3: Add the tracer to `main.py`**

If env `MLFLOW_TRACKING_URI` is set, pass `tracer=MlflowTracer(uri, experiment="opencode-demo")` to `OpencodeServer.start` and print `"traces: <uri>/#/experiments/<experiment_id>"` at the end; document it in the module docstring.

- [ ] **Step 4: Unit suite**

Run: `uv run pytest -m "not integration and not mlflow" -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_tracing_integration.py main.py
git commit -m "test: live run with a subagent is traced in MLflow; example uses the tracer"
```
