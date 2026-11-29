"""MlflowTracer against the local MLflow server (infra/mlflow). No model calls."""
import json
import os
import subprocess
import sys

import httpx
import pytest

from opencode_client import MlflowTracer, TraceBuilder

from .fakes import erec, rec
from .test_tracing import child_step, job_rec, run_started, step_ended, step_started, subagent_launch

pytestmark = pytest.mark.mlflow

URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
SESSION = "ses_mlflow_test"


def test_mlflow_roundtrip():
    import mlflow

    tracer = MlflowTracer(URI, experiment="opencode-tests")
    tb = TraceBuilder(SESSION, tracer)
    records = [run_started(), *subagent_launch(), step_ended(tokens={"input": 10, "output": 5}, cost=0.5),
               job_rec("running"), *child_step(), job_rec("completed", completed=2400),
               rec("auto_continue", attempt=1, message="go"),
               rec("inject.queued", id="i1", text="fyi", wake=False, extra={"nested": [1, 2]}),
               rec("turn", text="done", completed=True)]
    for r in records:  # the child step's tokens are the shared TOKENS (10/5, cost 0.5)
        r = json.loads(json.dumps(r).replace('"sessionID": "ses_test"', f'"sessionID": "{SESSION}"'))
        tb.record(r)
    tracer.flush()
    trace_id = tracer.trace_ids[-1]
    info = httpx.get(f"{URI}/api/3.0/mlflow/traces/{trace_id}").json()["trace"]["trace_info"]
    assert info["state"] == "OK" and info["trace_metadata"]["mlflow.trace.session"] == SESSION
    assert json.loads(info["trace_metadata"]["mlflow.trace.tokenUsage"])["total_tokens"] == 30
    assert json.loads(info["trace_metadata"]["mlflow.trace.cost"])["total_cost"] == pytest.approx(1.0)
    spans = {s.name: s for s in mlflow.get_trace(trace_id).data.spans}
    assert spans["subagent: bg"].parent_id == spans["prompt"].span_id
    assert spans["subagent"].attributes["opencode.child_session"] == "ses_child"
    assert any(s.parent_id == spans["subagent: bg"].span_id and s.span_type == "LLM" for s in spans.values())
    assert [e.name for e in spans["prompt"].events] == ["auto_continue", "inject.queued"]


def test_trace_buffer_outlives_long_runs():
    """MLflow drops live traces after MLFLOW_TRACE_BUFFER_TTL_SECONDS (default 1 h): the tracer raises it."""
    code = ("from opencode_client import MlflowTracer, TraceBuilder\n"
            f"t = MlflowTracer({URI!r}, experiment='opencode-tests')\n"
            "TraceBuilder('ses_ttl', t).record({'ts': '2026-11-29T10:00:00+00:00', 'kind': 'run.started', "
            "'origin': 'prompt', 'id': 'm', 'text': 'x'})\n"
            "from mlflow.tracing.trace_manager import InMemoryTraceManager\n"
            "print(InMemoryTraceManager.get_instance()._traces.ttl)\n")
    env = {k: v for k, v in os.environ.items() if k != "MLFLOW_TRACE_BUFFER_TTL_SECONDS"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert float(out.stdout.strip().splitlines()[-1]) >= 7 * 24 * 3600, out.stderr


def test_run_inside_a_user_span_is_its_own_trace():
    import mlflow

    tracer = MlflowTracer(URI, experiment="opencode-tests")
    tb = TraceBuilder(SESSION, tracer)
    with mlflow.start_span("user code") as outer:
        tb.record(rec("run.started", origin="prompt", id="m_user", text="x"))
        tb.record(rec("turn", run_id="m_user", text="y", completed=True))
    trace_id = tracer.trace_ids[-1]
    assert trace_id != outer.trace_id and trace_id.startswith("tr-")
    tracer.flush()
    spans = mlflow.get_trace(trace_id).data.spans
    assert [s.name for s in spans if s.parent_id is None] == ["prompt"]
