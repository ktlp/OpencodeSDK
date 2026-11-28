import asyncio
import json

import httpx

from opencode_client.events import EventBus, parse_sse


def sse(*events: dict) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def ev(type_: str, session_id: str | None = None) -> dict:
    data = {"sessionID": session_id} if session_id else {}
    return {"id": "evt_1", "type": type_, "data": data}


def stream(body: bytes):
    """Serve `body` on /api/event only (anything else is a 404)."""
    def handler(request):
        if request.url.path != "/api/event":
            return httpx.Response(404)
        return httpx.Response(200, content=body)
    return handler


def test_parse_sse_basic():
    lines = ['data: {"a": 1}', "", 'data: {"b": 2}', ""]
    assert list(parse_sse(lines)) == [{"a": 1}, {"b": 2}]


def test_parse_sse_multiline_data():
    lines = ['data: {"a":', "data: 1}", ""]
    assert list(parse_sse(lines)) == [{"a": 1}]


def test_parse_sse_ignores_comments():
    lines = [": keepalive", "event: message", 'data: {"a": 1}', "", ": ping", ""]
    assert list(parse_sse(lines)) == [{"a": 1}]


async def _wait_until(cond, timeout=3.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def test_bus_routes_by_session():
    body = sse(ev("session.idle", "ses_a"), ev("session.idle", "ses_b"), ev("server.connected"))
    client = httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(stream(body))
    )
    bus = EventBus(client, reconnect_delay=0.05)
    got_a, got_all = [], []
    bus.subscribe("ses_a", got_a.append)
    bus.subscribe("*", got_all.append)
    await bus.start()
    await _wait_until(lambda: len(got_a) >= 1 and len(got_all) >= 1)
    await bus.stop()

    assert got_a and all(e["data"]["sessionID"] == "ses_a" for e in got_a)
    assert all(e["type"] == "server.connected" for e in got_all)


async def test_bus_reconnects_and_calls_on_connect():
    calls = {"n": 0}

    def handler(request):
        assert request.url.path == "/api/event"
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, content=b"")  # stream closes immediately
        if calls["n"] == 2:
            return httpx.Response(200, content=sse(ev("session.idle", "ses_a")))
        return httpx.Response(200, content=b"")

    client = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))
    bus = EventBus(client, reconnect_delay=0.01)
    connects, got = [], []

    async def on_connect():
        connects.append(1)

    bus.add_on_connect(on_connect)
    bus.subscribe("ses_a", got.append)
    await bus.start()
    await _wait_until(lambda: len(got) == 1 and len(connects) >= 2)
    await bus.stop()


async def test_on_connect_remover_stops_callbacks():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, content=b"")  # every stream ends at once -> reconnect loop

    client = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))
    bus = EventBus(client, reconnect_delay=0.01)
    connects = []

    async def on_connect():
        connects.append(1)
        remove()

    remove = bus.add_on_connect(on_connect)
    await bus.start()
    await _wait_until(lambda: calls["n"] >= 4)
    await bus.stop()
    assert connects == [1]


async def test_read_timeout_reconnects():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("quiet stream", request=request)
        return httpx.Response(200, content=sse(ev("session.idle", "ses_a")))

    client = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))
    bus = EventBus(client, reconnect_delay=0.01, read_timeout=0.5)
    connects, got = [], []

    async def on_connect():
        connects.append(1)

    bus.add_on_connect(on_connect)
    bus.subscribe("ses_a", got.append)
    await bus.start()
    await _wait_until(lambda: got and calls["n"] >= 2)
    await bus.stop()
    assert got[0]["data"]["sessionID"] == "ses_a" and connects
