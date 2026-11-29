"""A real run that launches a subagent is traced live in the local MLflow server."""
import json
import os

import pytest

from opencode_client import MlflowTracer, OpencodeServer

from .conftest import TEST_MODEL

pytestmark = [pytest.mark.integration, pytest.mark.mlflow]

URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")


async def test_live_run_with_subagent_is_traced(tmp_path):
    import mlflow

    tracer = MlflowTracer(URI, experiment="opencode-tests")
    async with await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL,
                                          tracer=tracer) as server:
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
