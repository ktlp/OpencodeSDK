"""One OpenCode 2 session tree: prompt, log, wait for it (and its background work) to finish."""
from __future__ import annotations

import asyncio
import inspect
import secrets
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal

import httpx

from .log import SessionLog
from .model import ModelRef
from .resilience import Chain, Resilience, classify
from .state import RUN_ENDS as _RUN_ENDS
from .state import TreeState, wakes
from .tracing import TraceBuilder
from .turn import RunError, Turn

if TYPE_CHECKING:
    from .autocontinue import AutoContinue
    from .server import OpencodeServer

PermissionCallback = Callable[[dict], Awaitable[str] | str]
BackgroundCallback = Callable[[dict], Awaitable[None] | None]
Until = Literal["tree", "session"]


class SessionBusyError(Exception):
    pass


class SessionClosedError(Exception):
    """The session was closed while something was waiting on it."""


class ServerExitedError(RuntimeError):
    """The opencode server process exited while something was waiting on it."""


def new_message_id() -> str:
    return "msg_" + secrets.token_hex(12)


def _model_name(data: dict) -> str | None:
    model = data.get("model") or {}
    if not model.get("providerID") or not model.get("id"):
        return None
    return f"{model['providerID']}/{model['id']}" + (f"#{model['variant']}" if model.get("variant") else "")


def _error_text(error: dict | None) -> str:
    error = error or {}
    return str(error.get("message") or error.get("type") or "unknown error")[:300]


def _client_error(e: BaseException) -> dict:
    if isinstance(e, asyncio.CancelledError):
        return {"type": "client.cancelled"}
    return {"type": "client.error", "message": repr(e)}


class Session:
    _page_size = 200

    def __init__(
        self,
        server: "OpencodeServer",
        session_id: str,
        *,
        on_permission: PermissionCallback | None = None,
        on_background: BackgroundCallback | None = None,
        auto_continue: "AutoContinue | None" = None,
        resilience: Resilience | None = None,
    ) -> None:
        self.server = server
        self.id = session_id
        self.on_permission = on_permission
        self.on_background = on_background
        self.auto_continue = auto_continue
        self.resilience = resilience
        self.tracer = TraceBuilder(session_id, server.tracer) if server.tracer is not None else None
        self.log = SessionLog(server.log_dir / f"{session_id}.jsonl",
                              sink=self.tracer.record if self.tracer is not None else None)
        self.state = TreeState(session_id)
        self._cond = asyncio.Condition()
        self._outcome: str | None = None  # "failed" | "interrupted" for the current run
        self._run_error: dict | None = None
        self._attempts = 0  # auto-continue rounds since the last user prompt()
        self._inflight: dict[str, bool] = {}  # message id -> wake, while being sent (survive a resync)
        self._injected: set[str] = set()  # injected ids not yet delivered
        self._compaction: asyncio.Future | None = None
        self._tasks: set[asyncio.Task] = set()
        self._answering: set[str] = set()  # permission request ids already being answered
        self._buffer: list[dict] | None = None  # events held back while a resync snapshot is taken
        self._resync_lock = asyncio.Lock()
        self._fatal: BaseException | None = None  # closed / server gone: fail every waiter
        self._run_starts = 0  # root execution.started events seen (tells a new run from the one interrupted)
        self._resume_expected = 0  # interrupt?resume=true requests whose interruption is not an outcome
        self._stops = 0  # interrupt() calls: an auto-continue round must not follow a stop
        self._results_seen = 0  # background results enqueued in the root (a cancelled subagent sends one)
        self._subagent_seen: dict[str, set[str]] = {}  # child session id -> assistant message ids logged
        self._subagent_logs: set[asyncio.Task] = set()  # subagent.turn records being written
        self.subagent_turns: list[dict] = []  # every subagent.turn record of this session, oldest first
        self._children: dict[str, "Session"] = {}  # handles opened with subagent()
        self.parent: str | None = None  # on a subagent() handle: the session that launched the subagent
        self._models: dict[str, str] = {}  # session id -> model of its latest step
        self._parents: dict[str, str] = {}  # subagent session id -> the session that launched it
        self._agents: dict[str, str] = {}  # subagent session id -> its agent
        self._activity: dict[str, float] = {}  # session id -> loop time of its latest event
        self._executing: set[str] = set()  # sessions of the tree with a run in progress
        self._tools_running: dict[str, set[str]] = {}  # session id -> its tool calls in progress
        self._stalled = False  # the stall watchdog interrupted the root's run
        self._stalled_children: set[str] = set()  # subagents it interrupted
        self._revive_tasks: dict[str, asyncio.Task] = {}  # failed subagent -> its revival
        self._revive_chains: dict[str, Chain] = {}
        self.interrupt_grace = 2.0  # seconds a waking inbox item may wait after an interrupt before it counts as quiet
        server._sessions.add(self)
        self._unsubscribe = server.bus.subscribe("**", self._on_event)
        self._remove_on_connect = server.bus.add_on_connect(self.resync)

    @property
    def idle(self) -> bool:
        return self.state.idle

    # ---- events -------------------------------------------------------
    async def _on_event(self, event: dict) -> None:
        if self._buffer is not None:  # applied after the resync snapshot, so they win over it
            self._buffer.append(event)
            return
        await self._apply(event)

    async def _apply(self, event: dict) -> None:
        if not self.state.involves(event):
            return
        self.log.write("event", event=event)
        transitions = self.state.apply(event)
        self._track_activity(event)
        self._track_outcome(event)
        self._track_requests(event)
        for kind, payload in transitions:
            self._on_transition(kind, payload)
        await self._notify()

    def _track_activity(self, event: dict) -> None:
        """Models, parents and the root's model-call activity (stall watchdog); subagent failures."""
        etype = event.get("type")
        data = event.get("data") or {}
        sid = data.get("sessionID")
        if etype == "experimental.job.updated":
            info = data.get("info") or {}
            if info.get("childSessionID"):
                self._parents[info["childSessionID"]] = info.get("sessionID")
                if info.get("agent"):
                    self._agents[info["childSessionID"]] = info["agent"]
            return
        if not sid:
            return
        if etype == "session.step.started" and _model_name(data):
            self._models[sid] = _model_name(data)
        self._activity[sid] = asyncio.get_running_loop().time()
        tools = self._tools_running.setdefault(sid, set())
        if etype == "session.execution.started":
            self._executing.add(sid)
        elif etype in _RUN_ENDS or etype == "session.step.ended":
            tools.clear()
        elif etype == "session.tool.called" and data.get("id"):
            tools.add(data["id"])
        elif etype in ("session.tool.success", "session.tool.failed"):
            tools.discard(data.get("id"))
        elif etype == "session.inbox.enqueued":
            self._revival_result(data.get("item") or {})
        if etype in _RUN_ENDS:
            self._executing.discard(sid)
        if sid != self.id:
            if etype == "session.execution.failed":
                self._subagent_failed(sid, data.get("error") or {"type": "session.failed"})
            elif etype == "session.execution.interrupted" and sid in self._stalled_children:
                self._stalled_children.discard(sid)
                self._subagent_failed(sid, {"type": "client.stalled", "message": "the model call went silent"})

    def _track_outcome(self, event: dict) -> None:
        data = event.get("data") or {}
        if data.get("sessionID") != self.id:
            return
        etype = event.get("type")
        if etype == "session.execution.started":
            self._run_starts += 1
        elif etype == "session.inbox.enqueued" and wakes(data.get("item")) \
                and (data.get("item") or {}).get("type") == "synthetic":
            self._results_seen += 1
        if self._resume_expected and etype == "session.step.failed" and (data.get("error") or {}).get("type") == "aborted":
            return  # the step our interrupt-and-redirect cut short
        if self._resume_expected and etype == "session.execution.interrupted":
            self._resume_expected -= 1  # it resumes with the redirect: the run goes on
            return
        if etype in ("session.step.failed", "session.execution.failed"):
            if self._run_error is None and data.get("error"):
                self._run_error = data["error"]  # keep the first (root-cause) error of the run
            if etype == "session.execution.failed":
                self._outcome = "failed"
                self._run_error = self._run_error or {"type": "session.failed"}
        elif etype == "session.execution.interrupted":
            self._outcome = "interrupted"
            self._run_error = {"type": "session.interrupted"}

    def _track_requests(self, event: dict) -> None:
        etype = event.get("type")
        data = event.get("data") or {}
        if etype == "permission.asked":
            self._ask_permission(data)
        elif data.get("sessionID") == self.id and self._compaction is not None and not self._compaction.done():
            if etype == "session.compaction.ended":
                self._compaction.set_result(data)
            elif etype == "session.compaction.failed":
                self._compaction.set_exception(RunError(data.get("error") or data))

    def _ask_permission(self, request: dict) -> None:
        if request.get("id") in self._answering:
            return
        self._answering.add(request.get("id"))
        self._spawn(self._answer_permission(request))

    async def _answer_permission(self, request: dict) -> None:
        """Answer a permission request from this tree: callback decision, reject by default or on error."""
        decision, error = "reject", None
        if self.on_permission is not None:
            try:
                result = self.on_permission(request)
                if inspect.isawaitable(result):
                    result = await result
                if result not in ("once", "always", "reject"):
                    raise ValueError(f"invalid permission decision: {result!r}")
                decision = result
            except Exception as e:
                error = repr(e)
        sid = request.get("sessionID") or self.id
        status = None
        try:
            r = await self.server.http.post(f"/api/session/{sid}/permission/{request.get('id')}/reply",
                                            json={"decision": decision})
            status = r.status_code
            r.raise_for_status()
        except Exception as e:
            error = (f"{error}; " if error else "") + f"reply failed: {e!r}"
        self.log.write("permission", request=request, decision=decision, status=status,
                       **({"error": error} if error else {}))

    def _on_transition(self, kind: str, payload: dict) -> None:
        """React to state transitions (inject delivery, background jobs)."""
        if kind == "inbox.delivered":
            self._inflight.pop(payload.get("inboxID"), None)  # delivered: a resync must not revive it
            if payload.get("inboxID") in self._injected:
                self._injected.discard(payload["inboxID"])
                self.log.write("inject.delivered", id=payload["inboxID"])
        elif kind == "job.started":
            self.log.write("background.started", job=payload)
            if self.on_background is not None:
                self._spawn(self._call_background(payload))
        elif kind == "job.ended":
            self.log.write("background.ended", job=payload)
            if payload.get("kind") == "subagent" and payload.get("childSessionID"):
                task = self._spawn(self._log_subagent(payload))
                self._subagent_logs.add(task)
                task.add_done_callback(self._subagent_logs.discard)

    async def _log_subagent(self, job: dict) -> None:
        """Log what a subagent did in the round that just ended (text, thinking, tools, tokens).

        A subagent can be sent several rounds (follow-ups); each record covers only the assistant
        messages not logged before, so rounds do not repeat each other.
        """
        child = job["childSessionID"]
        seen = self._subagent_seen.setdefault(child, set())
        base = {"job_id": job.get("id"), "child": child, "agent": job.get("agent"),
                "description": job.get("description"), "status": job.get("status")}
        try:
            new = [m for m in await self._messages(child) if m.get("type") == "assistant" and m.get("id") not in seen]
        except Exception as e:
            self.log.write("subagent.turn", **base, error=_client_error(e))
            return
        seen.update(m.get("id") for m in new)
        turn = Turn.from_messages(new).to_record()
        turn.pop("messages", None)
        turn.pop("completed", None)
        record = self.log.write("subagent.turn", **base, **turn)
        self.subagent_turns.append(record)

    async def _call_background(self, job: dict) -> None:
        try:
            result = self.on_background(job)
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            self.log.write("background.callback_error", job_id=job.get("id"), error=repr(e))

    async def _notify(self) -> None:
        async with self._cond:
            self._cond.notify_all()

    async def _wait(self, predicate: Callable[[], bool], timeout: float | None = None) -> None:
        async with self._cond:
            await asyncio.wait_for(self._cond.wait_for(lambda: self._fatal is not None or predicate()), timeout)
        if self._fatal is not None:
            raise self._fatal

    async def _fail(self, exc: BaseException) -> None:
        """Wake every waiter with `exc` (session closed, server exited)."""
        if self._fatal is None:
            self._fatal = exc
            self.log.write("closed", reason=str(exc))
        await self._notify()

    def _spawn(self, coro) -> asyncio.Task:
        """Run slow work (callbacks, tracked runs) without blocking event dispatch."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _get(self, path: str, **params: Any) -> Any:
        r = await self.server.http.get(path, params=params or None)
        r.raise_for_status()
        return r.json()["data"]

    async def resync(self) -> None:
        """Re-read state from the server (startup, event-stream reconnect): missed events are gone.

        Reads jobs, then inbox, then active: the order the server moves through when background
        work ends (job running -> result enqueued -> job done -> session active), so a snapshot
        torn by concurrent progress can only look busier than it is. Events arriving meanwhile
        are applied after the snapshot, so they correct it rather than being overwritten by it.
        """
        async with self._resync_lock:
            self._buffer = []
            try:
                jobs = await self._get("/api/experimental/job", sessionID=self.id, descendants="true",
                                       status="running")
                inbox = await self._get(f"/api/session/{self.id}/inbox")
                active = await self._get("/api/session/active")
                self.state.sessions |= {j["sessionID"] for j in jobs or [] if j.get("sessionID")}
                permissions = []
                for sid in sorted(self.state.sessions):
                    permissions += await self._get(f"/api/session/{sid}/permission") or []
                self.state.reset(active=self.id in (active or {}), jobs=jobs or [], inbox=inbox or [])
                for msg_id, wake in self._inflight.items():  # sent but maybe not in the inbox yet
                    self.state.expect(msg_id, wake=wake)
            finally:
                buffered, self._buffer = self._buffer, None
                for event in buffered:
                    await self._apply(event)
            for request in permissions:  # asked while we were not listening
                self._ask_permission(request)
            self.log.write("resync", running=self.state.running, jobs=sorted(self.state.jobs),
                           pending=sorted(self.state.pending))
            await self._notify()

    # ---- runs ---------------------------------------------------------
    def _reset_run(self) -> None:
        self._outcome = None
        self._run_error = None

    async def _send(self, text: str, *, wake: bool, msg_id: str | None = None, attempts: int = 3) -> str:
        """Put a message in the session's inbox (steer: before the next model call).

        Network errors are retried with the same message id, which the server treats as the same
        message, so a retry never duplicates it. HTTP error statuses are not retried.
        """
        msg_id = msg_id or new_message_id()
        self.state.expect(msg_id, wake=wake)
        self._inflight[msg_id] = wake
        body = {"id": msg_id, "text": text, "delivery": "steer", "resume": wake}
        try:
            for attempt in range(1, attempts + 1):
                try:
                    r = await self.server.http.post(f"/api/session/{self.id}/prompt", json=body)
                    r.raise_for_status()
                    return msg_id
                except httpx.TransportError:
                    if attempt == attempts:
                        raise
                    await asyncio.sleep(0.2 * attempt)
        except BaseException:
            self.state.forget(msg_id)
            raise
        finally:
            self._inflight.pop(msg_id, None)
        return msg_id

    async def _drive(self, before: set[str], until: Until, *, raise_errors: bool, run_id: str) -> Turn | None:
        """Wait for the run(s) to finish, then build and log the Turn."""
        first_subagent = len(self.subagent_turns)
        chain: Chain | None = None  # set once the run failed and the resilience policy took over
        policy = self.resilience
        watchdog = self._spawn(self._watch_stalls()) if policy and policy.stall_timeout else None
        try:
            while True:
                done = (lambda: self.state.idle) if until == "tree" else (lambda: self.state.session_idle)
                await self._wait(lambda: done() or self._outcome in ("failed", "interrupted"))
                stops = self._stops
                await self._server_ready()
                new = [m for m in await self.messages() if m.get("id") not in before]
                self._outcome_from_history(new)
                if self._outcome in ("failed", "interrupted"):
                    error = self._run_error or {"type": "session.failed"}
                    if self._stalled and self._outcome == "interrupted":
                        error = {"type": "client.stalled", "message": "the model call went silent"}
                    if policy is not None and (self._outcome == "failed" or self._stalled):
                        chain = chain or Chain(policy, self._models.get(self.id))
                        if await self._recover(chain, error, run_id, stops):
                            continue
                    self.log.write("turn", run_id=run_id, error=error)
                    raise RunError(error)
                completed = await self._after_success(until, stops)
                if completed is not None:
                    break
            if chain is not None and chain.index and chain.models:  # back to the preferred model for later runs
                await self._set_model(self.id, chain.models[0])
            turn = Turn.from_messages(new, completed=completed)  # history read after the final round
            if self._subagent_logs:  # subagent rounds of this run are logged before the run's turn
                await asyncio.gather(*list(self._subagent_logs), return_exceptions=True)
            turn.subagents = self.subagent_turns[first_subagent:]
            self.log.write("turn", run_id=run_id, **turn.to_record())
            return turn
        except Exception as e:
            if not isinstance(e, RunError):
                self.log.write("turn", run_id=run_id, error=_client_error(e))
            if raise_errors:
                raise
            return None
        finally:
            if watchdog is not None:
                watchdog.cancel()

    # ---- resilience ---------------------------------------------------
    async def _server_ready(self) -> None:
        """Wait while the server restarts (a no-op when it is up)."""
        if not self.server.healthy.is_set():
            await self._wait(lambda: self.server.healthy.is_set())

    async def _set_model(self, session_id: str, model: str) -> None:
        r = await self.server.http.post(f"/api/session/{session_id}/model",
                                        json={"model": ModelRef.parse(model).to_json()})
        r.raise_for_status()

    async def _report_failure(self, record: dict) -> None:
        callback = self.resilience.on_failure if self.resilience else None
        if callback is None:
            return
        try:
            result = callback(record)
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            self.log.write("recover.callback_error", error=repr(e))

    async def _recover(self, chain: Chain, error: dict, run_id: str, stops: int) -> bool:
        """The run failed: wait, maybe switch model or compact, and continue it. False: give up."""
        policy = self.resilience
        if error.get("type") == "server.exited":  # not the model's fault: continue on the same model
            kind, model, wait = "restart", None, 0.0
        else:
            kind = "retry" if error.get("type") == "client.stalled" else classify(error)
            model = chain.next("retry" if kind == "compact" else kind)
            if model is False:
                self.log.write("recover", run_id=run_id, error=error, action="give_up", attempt=chain.failures)
                return False
            wait = min(1.0, policy.backoff) if kind == "switch" else policy.delay(chain.failures)
        record = self.log.write("recover", run_id=run_id, error=error, action=kind, attempt=chain.failures,
                                model=model or chain.model, wait=wait)
        await self._report_failure(record)
        await asyncio.sleep(wait)
        await self._server_ready()
        if self._stops != stops or self._fatal is not None:  # the user stopped it meanwhile
            return False
        if kind == "compact":
            try:
                await self.compact()
            except Exception as e:
                self.log.write("recover.compact_failed", error=repr(e))
        if model:
            await self._set_model(self.id, model)
        self._stalled = False
        self._reset_run()
        await self._send(policy.message.format(error=_error_text(error)), wake=True)
        return True

    async def _watch_stalls(self) -> None:
        """Interrupt runs (root or subagent) whose model call has been silent for stall_timeout.

        A step starts only once the provider answers, so a hung request shows as a running session
        with no tool call in progress; tool calls themselves may take as long as they need.
        """
        limit = self.resilience.stall_timeout
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(min(5.0, limit / 4))
            now = loop.time()
            for sid in list(self._executing):
                silent = now - self._activity.get(sid, now)
                if self._tools_running.get(sid) or silent <= limit:
                    continue
                if sid == self.id and self.state.running and not self._stalled:
                    self._stalled = True
                    self.log.write("stall", session=sid, silent_seconds=round(silent, 1))
                    try:
                        await self._interrupt(cancel_background=False)
                    except Exception as e:
                        self.log.write("interrupt.failed", error=repr(e))
                elif sid != self.id and sid not in self._stalled_children and self.resilience.subagents:
                    self._stalled_children.add(sid)
                    self.log.write("stall", session=sid, silent_seconds=round(silent, 1))
                    try:
                        r = await self.server.http.post(f"/api/session/{sid}/interrupt")
                        r.raise_for_status()
                    except httpx.HTTPError as e:
                        self._stalled_children.discard(sid)
                        self.log.write("interrupt.failed", session=sid, error=repr(e))

    def _subagent_failed(self, sid: str, error: dict) -> None:
        policy = self.resilience
        if policy is None or not policy.subagents or sid not in self.state.sessions:
            return
        task = self._revive_tasks.get(sid)
        if task is not None and not task.done():
            return
        chain = self._revive_chains.setdefault(sid, Chain(policy, self._models.get(sid)))
        self.state.revivals.add(sid)  # the tree stays busy until the revived subagent reports
        self._revive_tasks[sid] = self._spawn(self._revive(sid, chain, error))

    async def _revive(self, sid: str, chain: Chain, error: dict) -> None:
        """Continue a failed subagent (on a fallback model if needed); its parent gets the result."""
        agent = self._agents.get(sid)
        if error.get("type") == "server.exited":  # not the model's fault: same model, at once
            kind, model, wait = "restart", None, 0.0
        else:
            kind = "retry" if error.get("type") == "client.stalled" else classify(error)
            model = chain.next("retry" if kind == "compact" else kind)
            if model is False:
                self.log.write("recover", subagent=sid, agent=agent, error=error, action="give_up")
                self.state.revivals.discard(sid)
                await self._notify()
                return
            wait = min(1.0, self.resilience.backoff) if kind == "switch" else self.resilience.delay(chain.failures)
        record = self.log.write("recover", subagent=sid, agent=agent, error=error, action=kind,
                                attempt=chain.failures, model=model or chain.model, wait=wait)
        await self._report_failure(record)
        try:
            parent_id = self._parents.get(sid) or self.id
            parent = self if parent_id == self.id else await self.subagent(parent_id)
            await asyncio.sleep(wait)
            await self._server_ready()
            await parent.inject(f"Note: the {agent or 'subagent'} subagent ({sid}) was interrupted by an error "
                                f"({_error_text(error)}). It is being continued automatically and will report back; "
                                "do not relaunch it.")
            if model:
                await self._set_model(sid, model)
            child = await self.subagent(sid)
            await child.inject(self.resilience.message.format(error=_error_text(error)), wake=True)
        except Exception as e:
            self.log.write("recover.failed", subagent=sid, error=repr(e))
            self.state.revivals.discard(sid)
            await self._notify()

    def _revival_result(self, item: dict) -> None:
        """A revived subagent reported back: the tree no longer waits for it."""
        payload = item.get("payload") or {}
        meta = payload.get("metadata") or item.get("metadata") or {}
        child = meta.get("childID")
        if child in self.state.revivals and meta.get("state") in ("completed", "cancelled"):
            self.state.revivals.discard(child)
            chain = self._revive_chains.get(child)
            if chain is not None:
                chain.succeeded()
            job = {"kind": "subagent", "id": child, "childSessionID": child, "agent": self._agents.get(child),
                   "status": meta.get("state"), "description": payload.get("description")}
            task = self._spawn(self._log_subagent(job))
            self._subagent_logs.add(task)
            task.add_done_callback(self._subagent_logs.discard)

    async def _server_lost(self, code: int | None) -> None:
        """opencode serve exited and is being restarted: every run in progress in the tree is lost.

        The restarted server still lists the subagent jobs that were running as running, forever;
        they are dropped here and ignored from now on. With a Resilience policy their subagents are
        revived; the root's run fails (and is continued by the policy) only if the root was running.
        """
        state = self.state
        if state.idle and self._outcome is None:
            return
        error = {"type": "server.exited", "message": f"opencode serve exited with code {code}"}
        self.log.write("server.exited", code=code, jobs=sorted(state.jobs), revivals=sorted(state.revivals))
        lost = [j["childSessionID"] for j in state.jobs.values() if j.get("kind") == "subagent" and j.get("childSessionID")]
        lost += list(state.revivals)
        state.orphans |= set(state.jobs)
        state.jobs.clear()
        self._executing.clear()
        self._tools_running.clear()
        self._stalled_children.clear()
        revive = self.resilience is not None and self.resilience.subagents
        if state.running or state.pending or (lost and not revive):
            state.running = False
            self._outcome = "failed"
            self._run_error = error
        for child in dict.fromkeys(lost):
            task = self._revive_tasks.pop(child, None)
            if task is not None:
                task.cancel()
            state.revivals.discard(child)
            if revive:
                self._subagent_failed(child, error)
        await self._notify()

    def _outcome_from_history(self, new: list[dict]) -> None:
        """The latest `idle` message records how the last run ended, even if its event was missed."""
        if self._outcome is not None:
            return
        idles = [m for m in new if m.get("type") == "idle"]
        if not idles:
            return
        latest = max(idles, key=lambda m: (m.get("time") or {}).get("created", 0))
        outcome = latest.get("outcome")
        if outcome in ("failed", "interrupted"):
            self._outcome = outcome
            self._run_error = latest.get("error") or {"type": f"session.{outcome}"}

    async def _after_success(self, until: Until, stops: int) -> bool | None:
        """After a successful finish: True = done, False = done but incomplete (auto-continue
        exhausted, or interrupt() was called meanwhile), None = an auto-continue round was sent."""
        ac = self.auto_continue
        if ac is None or until != "tree":
            return True
        try:
            done = ac.condition(self)
            if inspect.isawaitable(done):
                done = await done
        except Exception as e:
            self.log.write("auto_continue.error", error=repr(e))
            raise
        if done:
            return True
        if self._stops != stops:  # the user asked to stop while we were deciding
            self.log.write("auto_continue.stopped", attempt=self._attempts)
            return False
        if self._attempts >= ac.max_attempts:
            return False
        self._attempts += 1
        self.log.write("auto_continue", attempt=self._attempts, message=ac.message)
        self._reset_run()
        await self._send(ac.message, wake=True)
        return None

    # ---- API ----------------------------------------------------------
    async def messages(self) -> list[dict]:
        """All messages, newest first."""
        return await self._messages(self.id)

    async def _messages(self, session_id: str) -> list[dict]:
        out: list[dict] = []
        params: dict = {"order": "desc", "limit": str(self._page_size)}
        while True:
            r = await self.server.http.get(f"/api/session/{session_id}/message", params=params)
            r.raise_for_status()
            body = r.json()
            page = body.get("data") or []
            out.extend(page)
            cursor = (body.get("cursor") or {}).get("next")
            if len(page) < self._page_size or not cursor:
                return out
            params = {"limit": str(self._page_size), "cursor": cursor}

    async def wait_idle(self, timeout: float | None = None, *, until: Until = "tree") -> None:
        await self._wait((lambda: self.state.idle) if until == "tree" else (lambda: self.state.session_idle), timeout)

    async def prompt(
        self,
        text: str,
        *,
        model: "str | ModelRef | None" = None,
        wait: bool = True,
        until: Until = "tree",
        timeout: float | None = None,
        interrupt_on_timeout: bool = False,
    ) -> Turn | None:
        """Send a user message and (by default) wait until the session and its background work finish.

        Raises SessionBusyError while not idle: mid-run input goes through inject(); TimeoutError
        after `timeout` seconds (the run keeps going on the server, unless interrupt_on_timeout=True:
        then it and its background work are interrupted first, which can take up to 30 s more, leaving
        the session usable; ignored with wait=False); SessionClosedError or
        ServerExitedError if the session is closed or the server process dies meanwhile.
        """
        if self._fatal is not None:
            raise self._fatal
        if not self.state.idle:
            raise SessionBusyError(f"session {self.id} is busy; use inject() for mid-run input")
        msg_id = new_message_id()
        self.state.expect(msg_id, wake=True)  # look busy before the first await
        self._inflight[msg_id] = True
        started = False
        try:
            if model is not None:
                r = await self.server.http.post(f"/api/session/{self.id}/model",
                                                json={"model": ModelRef.parse(model).to_json()})
                r.raise_for_status()
            before = {m.get("id") for m in await self.messages()}
            self._attempts = 0
            self._reset_run()
            self.log.write("run.started", origin="prompt", id=msg_id, text=text)
            started = True
            await self._send(text, wake=True, msg_id=msg_id)
        except BaseException as e:
            self.state.forget(msg_id)
            self._inflight.pop(msg_id, None)
            if started and isinstance(e, (Exception, asyncio.CancelledError)):
                self.log.write("turn", run_id=msg_id, error=_client_error(e))
            await self._notify()
            raise
        if not wait:
            self._spawn(self._drive(before, until, raise_errors=False, run_id=msg_id))
            return None
        try:
            return await asyncio.wait_for(self._drive(before, until, raise_errors=True, run_id=msg_id), timeout)
        except (TimeoutError, asyncio.CancelledError) as e:
            error = {"type": "client.timeout"} if isinstance(e, TimeoutError) else _client_error(e)
            try:
                if isinstance(e, TimeoutError) and interrupt_on_timeout:
                    await self.interrupt()
            except Exception as ie:
                self.log.write("interrupt.failed", error=repr(ie))
            finally:  # also when cancelled while interrupting: the run's trace must end
                # without interrupt_on_timeout the run goes on in opencode, but nobody waits for it
                self.log.write("turn", run_id=msg_id, error=error)
            raise

    async def inject(self, text: str, *, wake: bool = False, interrupt: bool = False) -> str:
        """Put outside information in front of the model; returns its message id.

        Running: delivered after the current tool, before the model's next call.
        Idle with background work: waits in the inbox and is delivered when the background
        result wakes the session. Fully idle: seen on the next run, or now with wake=True.
        interrupt=True: act on it now. A running tool is cut short (interrupt with resume) and the
        run continues with this text; otherwise it is wake=True. Not on a subagent handle: OpenCode
        cancels a subagent's job when its session is interrupted, even to resume, and its parent
        would stop waiting for it. There the text is delivered after the running tool, as without
        interrupt (logged as `inject.interrupt_skipped`).
        """
        if not text or not text.strip():
            raise ValueError("injected text must not be empty")
        msg_id = new_message_id()
        wake = wake or interrupt
        if interrupt and self.parent is not None:
            interrupt = False
            self.log.write("inject.interrupt_skipped", id=msg_id, reason="subagent: an interrupt cancels its job")
        start_run = wake and self.state.idle
        if start_run:
            self.state.expect(msg_id, wake=True)  # look busy before the first await
        self._injected.add(msg_id)
        self.log.write("inject.queued", id=msg_id, text=text, wake=wake, **({"interrupt": True} if interrupt else {}))
        started = False
        try:
            before = {m.get("id") for m in await self.messages()} if start_run else set()
            if start_run:
                self._reset_run()
                self.log.write("run.started", origin="inject", id=msg_id, text=text)
                started = True
            await self._send(text, wake=wake, msg_id=msg_id)
        except BaseException as e:
            self.state.forget(msg_id)
            self._injected.discard(msg_id)
            self.log.write("inject.failed", id=msg_id, error=repr(e))
            if started and isinstance(e, (Exception, asyncio.CancelledError)):
                self.log.write("turn", run_id=msg_id, error=_client_error(e))
            await self._notify()
            raise
        if start_run:
            self._spawn(self._drive(before, "tree", raise_errors=False, run_id=msg_id))
        # Cut the running step short so the model acts on the text now; not if it already reached the
        # model at a step boundary (the interrupt would cut the step acting on it).
        if interrupt and self.state.running and msg_id in self.state.pending:
            self._resume_expected += 1  # before the request: the event can beat the response
            try:
                r = await self.server.http.post(f"/api/session/{self.id}/interrupt", params={"resume": "true"})
                r.raise_for_status()
                if not self._interrupted(r):
                    self._resume_expected -= 1  # nothing was running any more: no interruption to ignore
            except BaseException as e:
                self._resume_expected = max(0, self._resume_expected - 1)
                if not isinstance(e, Exception):
                    raise
                # the text is queued and will be delivered at the next step boundary anyway
                self.log.write("interrupt.failed", id=msg_id, error=repr(e))
        return msg_id

    @staticmethod
    def _interrupted(response: httpx.Response) -> bool:
        body = response.json() if response.content else {}
        body = body.get("data", body) if isinstance(body, dict) else {}
        return bool(isinstance(body, dict) and body.get("interrupted"))

    async def interrupt(self, *, cancel_background: bool = True, timeout: float | None = 30) -> bool:
        """Stop now: interrupt the running agent (its running tool is killed) and, by default, cancel
        the tree's background jobs; wait until the session is usable. The session keeps its history.

        Returns whether anything was stopped. A prompt() waiting on the run raises
        RunError(session.interrupted), and no auto-continue round follows. Cancelled subagents report
        back to the parent, which wakes up; such runs are interrupted too. cancel_background=False
        stops only the root's agent: background jobs keep running (and the session stays busy until
        they end). Raises TimeoutError if the server has not stopped after `timeout` seconds.
        """
        if self._fatal is not None:
            raise self._fatal
        self._stops += 1
        for sid in list(self.state.revivals):  # stop reviving failed subagents too
            task = self._revive_tasks.get(sid)
            if task is not None:
                task.cancel()
            self.state.revivals.discard(sid)
            try:
                await self.server.http.post(f"/api/session/{sid}/interrupt")
            except httpx.HTTPError:
                pass
        return await self._interrupt(cancel_background=cancel_background, timeout=timeout)

    async def _interrupt(self, *, cancel_background: bool = True, timeout: float | None = 30) -> bool:
        state = self.state
        jobs = lambda: [j for j in state.jobs if cancel_background]  # noqa: E731
        if not state.running and not state.pending and not jobs():
            return False
        self.log.write("interrupt", cancel_background=cancel_background, running=state.running,
                       jobs=sorted(jobs()))
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        stopped, cancelled, interrupted_run = False, set(), -1
        results_due = self._results_seen  # a cancelled subagent's result wakes the root a moment later

        def remaining() -> float | None:
            return None if deadline is None else max(0.0, deadline - loop.time())

        async def wait(predicate, limit: float | None) -> None:
            try:
                await self._wait(predicate, limit)
            except TimeoutError:
                if deadline is not None and remaining() <= 0:
                    raise TimeoutError(f"interrupt: session {self.id} still busy after {timeout}s "
                                       f"(running={state.running}, jobs={sorted(state.jobs)}, "
                                       f"pending={sorted(state.pending)})") from None
                raise

        def capped(seconds: float) -> float:
            return seconds if deadline is None else min(seconds, remaining())

        while True:
            if state.running and self._run_starts != interrupted_run:
                interrupted_run = self._run_starts  # the root first: its running tool dies at once
                r = await self.server.http.post(f"/api/session/{self.id}/interrupt")
                r.raise_for_status()
                stopped = self._interrupted(r) or stopped
            for jid in [j for j in jobs() if j not in cancelled]:
                cancelled.add(jid)
                kind = (state.jobs.get(jid) or {}).get("kind")
                try:
                    r = await self.server.http.post(f"/api/experimental/job/{jid}/cancel")
                    status = r.status_code
                except httpx.TransportError as e:
                    self.log.write("interrupt.cancel_failed", job=jid, error=repr(e))
                    continue
                if status < 400:
                    stopped = True
                    results_due += kind == "subagent"
                elif status not in (404, 409):  # 404/409: it had already finished
                    self.log.write("interrupt.cancel_failed", job=jid, status=status)
            if state.running and self._run_starts != interrupted_run:
                continue
            if state.running or jobs():
                await wait(lambda: (state.running and self._run_starts != interrupted_run)
                           or bool(set(jobs()) - cancelled) or (not state.running and not jobs()), remaining())
                continue
            if self._results_seen < results_due:  # cancelled, but its result has not reached the root yet
                try:
                    await wait(lambda: state.running or bool(jobs()) or self._results_seen >= results_due,
                               capped(self.interrupt_grace))
                except TimeoutError:
                    if deadline is not None and remaining() <= 0:
                        raise
                    results_due = self._results_seen  # it is not coming
                continue
            if not state.pending:
                break
            # A waking item is waiting: a run may be about to start (interrupt it), or it stays put.
            ours = state.pending & state._expected  # our own prompt/inject: wait for its run
            try:
                await wait(lambda: state.running or bool(jobs()) or not state.pending,
                           remaining() if ours else capped(self.interrupt_grace))
            except TimeoutError:
                if deadline is not None and remaining() <= 0:
                    raise
                state.quiet |= state.pending - state._expected  # interrupted without resume: no longer wake it
                state.pending &= state._expected
        await self._notify()
        return stopped

    def background_jobs(self) -> list[dict]:
        """Running background jobs of this session tree (subagents, shells, ...)."""
        return list(self.state.jobs.values())

    async def subagent(self, job_or_session_id: "dict | str") -> "Session":
        """A Session for one of this tree's subagents (a background job dict or its child session id).

        Use it to steer the subagent directly: `await (await session.subagent(job)).inject(text)`.
        The handle has its own log, <log_dir>/<child id>.jsonl; this session's log keeps recording
        the subagent's events as well.
        """
        child = job_or_session_id.get("childSessionID") if isinstance(job_or_session_id, dict) else job_or_session_id
        if not child or child not in self.state.sessions or child == self.id:
            raise ValueError(f"{child!r} is not a subagent of session {self.id}")
        handle = self._children.get(child)
        if handle is None or handle._fatal is not None:
            handle = self._children[child] = await self.server.session(child)
            handle.parent = self._parents.get(child, self.id)
        return handle

    def _require_idle(self, action: str) -> None:
        if not self.state.idle:
            raise SessionBusyError(f"cannot {action} session {self.id} while it is busy")

    async def fork(self, before: str | None = None) -> "Session":
        """Branch this conversation (before a message, or at its end) into a new session."""
        self._require_idle("fork")
        r = await self.server.http.post(f"/api/session/{self.id}/fork", json={"before": before} if before else {})
        r.raise_for_status()
        child = Session(self.server, r.json()["data"]["id"], on_permission=self.on_permission,
                        on_background=self.on_background, auto_continue=self.auto_continue,
                        resilience=self.resilience)
        await child.resync()
        for s in (self, child):
            s.log.write("fork", parent=self.id, child=child.id, before=before)
        return child

    async def compact(self, *, timeout: float = 300) -> str:
        """Summarize the conversation with opencode's compaction; returns the summary text."""
        self._require_idle("compact")
        run_id = "cmp_" + secrets.token_hex(12)
        self.log.write("run.started", origin="compact", id=run_id, text=None)
        self._compaction = asyncio.get_running_loop().create_future()
        try:
            try:
                r = await self.server.http.post(f"/api/session/{self.id}/compact", json={"delivery": "queue"})
                r.raise_for_status()
                data = await asyncio.wait_for(self._compaction, timeout)
            finally:
                self._compaction = None
            await self.wait_idle(timeout, until="session")
        except (Exception, asyncio.CancelledError) as e:
            self.log.write("compact", run_id=run_id, error=e.error if isinstance(e, RunError) else _client_error(e))
            raise
        self.log.write("compact", run_id=run_id, text=data.get("text"), tokens=data.get("tokens"))
        return data.get("text") or ""

    def close(self) -> None:
        """Stop listening; anything waiting on this session raises SessionClosedError."""
        self._unsubscribe()
        self._remove_on_connect()
        self.server._sessions.discard(self)
        for child in self._children.values():
            child.close()
        for task in list(self._tasks):
            task.cancel()
        if self._fatal is None:
            self._fatal = SessionClosedError(f"session {self.id} was closed")
            self.log.write("closed", reason="session closed")
            try:
                asyncio.get_running_loop().create_task(self._notify())
            except RuntimeError:  # no running loop: nobody can be waiting
                pass
