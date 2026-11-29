"""MLflow backend for TraceBuilder: spans stream to an MLflow tracking server as they end.

    tracer = MlflowTracer("http://localhost:5000", experiment="opencode")
    server = await OpencodeServer.start(..., tracer=tracer)

Needs the `mlflow` extra (`opencode-client[mlflow]`, i.e. mlflow-tracing). MLflow's tracking
URI is process-global, so one process traces to one MLflow server.

MLflow keeps a live trace in memory for MLFLOW_TRACE_BUFFER_TTL_SECONDS (default 1 hour, counted
from the trace's start) and silently drops it after that. Agent runs can be longer, so the
tracer raises the default to 7 days, unless you set the variable yourself. It must be in effect
before the process starts its first MLflow trace, so create the tracer before any other MLflow
tracing you do.
"""
from __future__ import annotations

import json
import os
from typing import Any

TRACE_BUFFER_TTL_SECONDS = 7 * 24 * 3600


def _primitive(value: Any) -> Any:
    """OTel span-event attributes must be primitives: encode anything else as JSON."""
    return value if isinstance(value, (str, bool, int, float)) else json.dumps(value, default=str)


class MlflowTracer:
    def __init__(self, tracking_uri: str, experiment: str = "opencode") -> None:
        os.environ.setdefault("MLFLOW_TRACE_BUFFER_TTL_SECONDS", str(TRACE_BUFFER_TTL_SECONDS))
        try:
            import mlflow
        except ImportError as e:
            raise RuntimeError("MLflow tracing needs the extra: install opencode-client[mlflow]") from e
        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        self.tracking_uri = tracking_uri
        self.experiment_id: str = mlflow.set_experiment(experiment).experiment_id
        self.trace_ids: list[str] = []  # every trace (root span) started by this tracer

    def start_span(self, name: str, *, span_type: str, parent: Any | None, start_ns: int,
                   inputs: Any = None, attributes: dict | None = None,
                   metadata: dict | None = None, tags: dict | None = None) -> Any:
        if parent is not None:
            return self._mlflow.start_span_no_context(name, span_type=span_type, parent_span=parent, inputs=inputs,
                                                      attributes=attributes, start_time_ns=start_ns)
        # A run is always its own trace, even when prompt() is called inside the caller's MLflow span:
        # with that span as the current context, MLflow would make the run a child and drop it.
        from mlflow.tracing.provider import get_context_api
        from opentelemetry.context import Context

        context_api = get_context_api()
        token = context_api.attach(Context())
        try:
            span = self._mlflow.start_span_no_context(
                name, span_type=span_type, inputs=inputs, attributes=attributes, start_time_ns=start_ns,
                metadata=metadata, tags=tags, experiment_id=self.experiment_id)
        finally:
            context_api.detach(token)
        self.trace_ids.append(span.trace_id)
        return span

    def end_span(self, span: Any, *, end_ns: int, outputs: Any = None,
                 attributes: dict | None = None, error: str | None = None) -> None:
        from mlflow.entities import SpanStatus, SpanStatusCode

        status = SpanStatus(SpanStatusCode.ERROR, error) if error else SpanStatus(SpanStatusCode.OK)
        span.end(outputs=outputs, attributes=attributes, status=status, end_time_ns=end_ns)

    def add_event(self, span: Any, name: str, *, time_ns: int, attributes: dict) -> None:
        from mlflow.entities import SpanEvent

        span.add_event(SpanEvent(name, timestamp=time_ns,
                                 attributes={k: _primitive(v) for k, v in attributes.items() if v is not None}))

    def flush(self) -> None:
        self._mlflow.flush_trace_async_logging()
