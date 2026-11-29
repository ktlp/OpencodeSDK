"""Turn a session's log records into trace spans, live, on a pluggable backend (MLflow by default).

A `TraceBuilder` is the sink of one session's `SessionLog`: it sees every OpenCode event of the
session tree plus the client's own records (`run.started`, `turn`, `inject.queued`, ...), and
drives a `SpanBackend`: one root span per run, with model steps, tool calls and subagents below
it, and injection / auto-continue markers as span events.
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Protocol

_MS = 1_000_000
_MARKERS = ("inject.queued", "inject.delivered", "auto_continue", "interrupt")


class SpanBackend(Protocol):
    def start_span(self, name: str, *, span_type: str, parent: Any | None, start_ns: int,
                   inputs: Any = None, attributes: dict | None = None,
                   metadata: dict | None = None, tags: dict | None = None) -> Any: ...

    def end_span(self, span: Any, *, end_ns: int, outputs: Any = None,
                 attributes: dict | None = None, error: str | None = None) -> None: ...

    def add_event(self, span: Any, name: str, *, time_ns: int, attributes: dict) -> None: ...

    def flush(self) -> None: ...


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        return str(error.get("message") or error.get("type") or error)
    return str(error) if error else "error"


def _record_ns(record: dict) -> int:
    try:
        return int(datetime.fromisoformat(record["ts"]).timestamp() * 1e9)
    except (KeyError, TypeError, ValueError):
        return time.time_ns()


class TraceBuilder:
    def __init__(self, session_id: str, backend: SpanBackend) -> None:
        self.session_id = session_id
        self.backend = backend
        self._fork_of: str | None = None
        # Runs replaced by a newer run before their ending record arrived (a spawned run's `turn` can
        # land after the next run started): run id -> (run span, its spans still open).
        self._finishing: dict[str, tuple[Any, list[Any]]] = {}
        self._reset()

    def _reset(self) -> None:
        self._run: Any | None = None
        self._run_id: str | None = None
        self._open: list[Any] = []  # spans under the run that have not ended, in start order
        self._steps: dict[str, dict] = {}  # assistantMessageID -> {span, sid, reasoning, text}
        self._tools: dict[str, dict] = {}  # call id -> {span, name, start, input, attrs, mid, sid}
        self._jobs: dict[str, dict] = {}  # subagent job id -> {span, child}
        self._child_span: dict[str, Any] = {}  # child session id -> its open subagent span
        self._launch: dict[str, dict] = {}  # child session id -> {agent, prompt} of the launching call
        self._last_text: dict[str, str] = {}  # session id -> last text.ended

    # ---- records --------------------------------------------------------
    def record(self, record: dict) -> None:
        kind = record.get("kind")
        if kind == "event":
            if self._run is not None:
                self._on_event(record.get("event") or {})
            return
        ns = _record_ns(record)
        if kind == "run.started":
            if self._run is not None:
                if self._run_id:  # it still gets its own ending record
                    self._finishing[self._run_id] = (self._run, list(self._open))
                    self._reset()
                else:
                    self._end_run(ns, error="superseded")
            self._start_run(record, ns)
        elif kind == "fork":
            if record.get("child") == self.session_id:
                self._fork_of = record.get("parent")
        elif kind in ("turn", "compact"):
            self._on_ending(kind, record, ns)
        elif kind == "closed":
            reason = str(record.get("reason") or "closed")
            for run_id in list(self._finishing):
                span, open_spans = self._finishing.pop(run_id)
                self._finish(span, open_spans, ns, error=reason, children_error=reason)
            if self._run is not None:
                self._end_run(ns, error=reason, children_error=reason)
        elif kind in _MARKERS and self._run is not None:
            attrs = {k: v for k, v in record.items() if k not in ("ts", "kind")}
            self.backend.add_event(self._run, kind, time_ns=ns, attributes=attrs)

    def _on_ending(self, kind: str, record: dict, ns: int) -> None:
        """`turn` / `compact`: end the run they belong to (by run_id when the record carries one)."""
        if record.get("error"):
            result: dict = {"error": _error_text(record["error"])}
        elif kind == "turn":
            attrs = {k: v for k, v in (("opencode.tokens", record.get("tokens")),
                                       ("opencode.cost", record.get("cost"))) if v is not None}
            result = {"outputs": {"text": record.get("text"), "completed": record.get("completed")},
                      "attributes": attrs}
        else:
            result = {"outputs": {"text": record.get("text"), "tokens": record.get("tokens")}}
        run_id = record.get("run_id")
        if run_id and run_id in self._finishing:
            span, open_spans = self._finishing.pop(run_id)
            self._finish(span, open_spans, ns, **result)
        elif self._run is not None and (not run_id or not self._run_id or run_id == self._run_id):
            self._end_run(ns, **result)

    def _start_run(self, record: dict, ns: int) -> None:
        origin = record.get("origin") or "prompt"
        text = record.get("text")
        self._run = self.backend.start_span(
            origin, span_type="AGENT", parent=None, start_ns=ns,
            inputs={"text": text} if text is not None else None,
            attributes={"opencode.session_id": self.session_id, "opencode.origin": origin},
            metadata={"mlflow.trace.session": self.session_id},
            tags={"opencode.fork_of": self._fork_of} if self._fork_of else None)
        self._run_id = record.get("id")

    def _finish(self, run: Any, open_spans: list[Any], ns: int, *, outputs: Any = None,
                attributes: dict | None = None, error: str | None = None,
                children_error: str = "unfinished") -> None:
        """End a run's open spans (innermost first), then the run; every end is attempted."""
        first: Exception | None = None
        for span in reversed(open_spans):
            try:
                self.backend.end_span(span, end_ns=ns, error=children_error)
            except Exception as e:
                first = first or e
        try:
            self.backend.end_span(run, end_ns=ns, outputs=outputs, attributes=attributes, error=error)
        except Exception as e:
            first = first or e
        if first is not None:
            raise first

    def _end_run(self, ns: int, **kw: Any) -> None:
        try:
            self._finish(self._run, self._open, ns, **kw)
        finally:
            self._reset()

    def _start(self, name: str, span_type: str, parent: Any, start_ns: int, **kw: Any) -> Any:
        span = self.backend.start_span(name, span_type=span_type, parent=parent, start_ns=start_ns, **kw)
        self._open.append(span)
        return span

    def _end(self, span: Any, end_ns: int, **kw: Any) -> None:
        self.backend.end_span(span, end_ns=end_ns, **kw)
        self._open.remove(span)  # only once ended: a span whose end failed is retried when the run ends

    def _parent_for(self, sid: str | None) -> Any:
        if sid == self.session_id:
            return self._run
        return self._child_span.get(sid, self._run)

    # ---- events ---------------------------------------------------------
    def _on_event(self, event: dict) -> None:
        etype = event.get("type") or ""
        data = event.get("data") or {}
        if not isinstance(data, dict):
            return
        created = event.get("created")
        ns = int(created) * _MS if isinstance(created, (int, float)) else time.time_ns()
        sid = data.get("sessionID")
        mid = data.get("assistantMessageID")
        if etype == "session.step.started":
            self._step_started(data, sid, mid, ns)
        elif etype in ("session.reasoning.ended", "session.text.ended"):
            if etype == "session.text.ended" and sid:
                self._last_text[sid] = data.get("text") or ""
            step = self._steps.get(mid)
            if step is not None:
                step["reasoning" if etype == "session.reasoning.ended" else "text"].append(data.get("text") or "")
        elif etype == "session.step.ended":
            self._step_ended(data, mid, ns)
        elif etype == "session.step.failed":
            step = self._steps.pop(mid, None)
            if step is not None:
                self._end(step["span"], ns, error=_error_text(data.get("error")))
        elif etype.startswith("session.tool."):
            self._on_tool(etype, data, sid, mid, ns)
        elif etype == "experimental.job.updated":
            self._on_job(data.get("info") or {}, ns)

    def _on_job(self, info: dict, ns: int) -> None:
        """Subagent jobs: one AGENT span per job (a follow-up round is a new job on the same child)."""
        jid, child = info.get("id"), info.get("childSessionID")
        if info.get("kind") != "subagent" or not jid:
            return
        times = info.get("time") or {}
        if info.get("status") == "running":
            if jid in self._jobs:
                return
            started = times.get("started")
            start_ns = int(started) * _MS if isinstance(started, (int, float)) else ns
            launch = self._launch.get(child) or {"agent": info.get("agent")}
            span = self._start(f"subagent: {info.get('description') or info.get('agent') or child}", "AGENT",
                               self._parent_for(info.get("sessionID")), start_ns, inputs=launch,
                               attributes={"opencode.child_session": child, "opencode.job_id": jid,
                                           "opencode.agent": info.get("agent")})
            self._jobs[jid] = {"span": span, "child": child}
            if child:
                self._child_span[child] = span
            return
        job = self._jobs.pop(jid, None)
        if job is None:
            return
        if self._child_span.get(job["child"]) is job["span"]:
            del self._child_span[job["child"]]
        completed = times.get("completed")
        end_ns = int(completed) * _MS if isinstance(completed, (int, float)) else ns
        status = info.get("status")
        self._end(job["span"], end_ns, outputs={"text": self._last_text.get(job["child"], "")},
                  error=None if status == "completed" else f"subagent {status}")

    def _step_started(self, data: dict, sid: str | None, mid: str | None, ns: int) -> None:
        if not mid or mid in self._steps:
            return
        model = data.get("model") or {}
        started = data.get("started")
        start_ns = int(started) * _MS if isinstance(started, (int, float)) else ns
        model_name = "/".join(p for p in (model.get("providerID"), model.get("id")) if p)
        if model.get("variant") and model["variant"] != "default":
            model_name += f"#{model['variant']}"
        span = self._start(model.get("id") or "step", "LLM", self._parent_for(sid), start_ns,
                           attributes={"opencode.session_id": sid, "opencode.agent": data.get("agent"),
                                       "opencode.model": model_name})
        self._steps[mid] = {"span": span, "sid": sid, "reasoning": [], "text": []}

    def _step_ended(self, data: dict, mid: str | None, ns: int) -> None:
        step = self._steps.pop(mid, None)
        if step is None:
            return
        tokens = data.get("tokens") or {}
        cache = tokens.get("cache") or {}
        inp = int(tokens.get("input") or 0) + int(cache.get("read") or 0) + int(cache.get("write") or 0)
        out = int(tokens.get("output") or 0)
        attrs: dict = {"opencode.finish": data.get("finish"), "opencode.tokens": tokens,
                       "mlflow.chat.tokenUsage": {"input_tokens": inp, "output_tokens": out,
                                                  "total_tokens": inp + out}}
        if data.get("cost") is not None:
            attrs["mlflow.llm.cost"] = {"total_cost": data["cost"]}
        self._end(step["span"], ns, attributes=attrs,
                  outputs={"reasoning": "\n".join(step["reasoning"]), "text": "\n".join(step["text"])})

    def _on_tool(self, etype: str, data: dict, sid: str | None, mid: str | None, ns: int) -> None:
        call = data.get("id")
        if not call:
            return
        tool = self._tools.get(call)
        if etype == "session.tool.input.started":
            if tool is None:
                self._tools[call] = {"span": None, "name": data.get("name"), "start": ns, "input": None,
                                     "attrs": {}, "mid": mid, "sid": sid}
        elif etype == "session.tool.called":
            if tool is None:
                tool = self._tools[call] = {"span": None, "name": data.get("name"), "start": ns, "input": None,
                                            "attrs": {}, "mid": mid, "sid": sid}
            if tool["span"] is None:
                tool["input"] = data.get("input")
                self._start_tool(tool)
        elif etype == "session.tool.progress":
            child = (data.get("metadata") or {}).get("sessionID")
            if tool is not None and child:
                tool["attrs"]["opencode.child_session"] = child
                if tool["name"] == "subagent" and isinstance(tool["input"], dict):
                    self._launch[child] = {"agent": tool["input"].get("agent"),
                                           "prompt": tool["input"].get("prompt")}
        elif etype in ("session.tool.success", "session.tool.failed"):
            tool = self._tools.pop(call, None)
            if tool is None:
                return
            if tool["span"] is None:
                self._start_tool(tool)
            if etype == "session.tool.success":
                self._end(tool["span"], ns, attributes=tool["attrs"],
                          outputs={"content": data.get("content"), "metadata": data.get("metadata")})
            else:
                self._end(tool["span"], ns, attributes=tool["attrs"], error=_error_text(data.get("error")))

    def _start_tool(self, tool: dict) -> None:
        step = self._steps.get(tool["mid"])
        parent = step["span"] if step is not None else self._parent_for(tool["sid"])
        tool["span"] = self._start(tool["name"] or "tool", "TOOL", parent, tool["start"], inputs=tool["input"])
