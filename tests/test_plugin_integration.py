import pytest

from opencode_client.queue import format_marker
from opencode_client.server import OpencodeServer

from .conftest import TEST_MODEL

pytestmark = pytest.mark.integration

ECHO_PROMPT = "Run the shell command `echo hi` with your bash tool, then reply with the word done."


async def _run_echo(server: OpencodeServer) -> tuple[str, list[str]]:
    sid = (await server.http.post("/session", json={})).json()["id"]
    return sid, await _echo_in(server, sid)


async def _echo_in(server: OpencodeServer, sid: str) -> list[str]:
    provider, model = server.model
    r = await server.http.post(
        f"/session/{sid}/message",
        json={"model": {"providerID": provider, "modelID": model},
              "parts": [{"type": "text", "text": ECHO_PROMPT}]},
        timeout=300,
    )
    r.raise_for_status()
    msgs = (await server.http.get(f"/session/{sid}/message")).json()
    return [p["state"].get("output", "") for m in msgs for p in m["parts"] if p["type"] == "tool"]


async def test_server_starts_and_is_healthy(tmp_path):
    server = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        assert (await server.http.get("/global/health")).status_code == 200
    finally:
        await server.close()
    assert server.proc.returncode is not None


async def test_plugin_appends_queued_item_to_next_tool_result(tmp_path):
    server = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        sid = (await server.http.post("/session", json={})).json()["id"]
        item = server.queue.enqueue(sid, "PINEAPPLE-7")
        outputs = await _echo_in(server, sid)
        assert any(format_marker(item) in o for o in outputs), outputs
        assert server.queue.pending(sid) == 0
    finally:
        await server.close()


async def test_plugin_failure_does_not_break_tool(tmp_path):
    bogus_root = tmp_path / "not_a_dir"
    bogus_root.write_text("x")
    server = await OpencodeServer.start(directory=tmp_path, inject_root=bogus_root, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        _, outputs = await _run_echo(server)
        assert any("hi" in o for o in outputs), outputs
        assert not any("External update" in o for o in outputs)
    finally:
        await server.close()
