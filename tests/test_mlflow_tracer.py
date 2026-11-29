"""MlflowTracer against the local MLflow server (infra/mlflow). No model calls."""
import json
import os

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
