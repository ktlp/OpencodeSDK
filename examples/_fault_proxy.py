"""A local proxy in front of a model API that breaks requests on purpose (for examples/05_resilience.py).

Point a model at it in opencode.json (`providers.<id>.models.<model>.settings.baseURL`); each
model request then either goes through to the real endpoint, or, with probability `rate`, fails:

    500      upstream error            429      rate limited
    drop     connection cut mid-answer hang     no answer at all
    401      invalid API key           garbage  a malformed response

Requests are forwarded with their headers untouched; nothing is stored or logged.
"""
from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from typing import Callable

import httpx

FAULTS = ("500", "429", "drop", "hang", "401", "garbage")
_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "content-encoding"}


class FaultProxy:
    def __init__(self, upstream: str, *, rate: float = 0.3, faults: tuple[str, ...] = FAULTS,
                 seed: int | None = None, on_fault: Callable[[str], None] | None = None) -> None:
        self.upstream = upstream.rstrip("/")
        self.rate = rate
        self.faults = faults
        self.on_fault = on_fault
        self.counts: Counter = Counter()  # "ok" and each fault, per model request
        self._rng = random.Random(seed)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30))
        self._server: asyncio.base_events.Server | None = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    async def start(self) -> "FaultProxy":
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        await self._client.aclose()

    def _pick(self) -> str:
        mode = self._rng.choice(self.faults) if self._rng.random() < self.rate else "ok"
        self.counts[mode] += 1
        if mode != "ok" and self.on_fault is not None:
            self.on_fault(mode)
        return mode

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, headers, body = await _read_request(reader)
        except Exception:
            writer.close()
            return
        mode = self._pick() if method == "POST" else "ok"
        try:
            if mode in ("500", "429", "401"):
                status = {"500": "500 Internal Server Error", "429": "429 Too Many Requests", "401": "401 Unauthorized"}
                data = json.dumps({"error": {"message": f"injected fault: {mode}", "type": "injected"}}).encode()
                writer.write(f"HTTP/1.1 {status[mode]}\r\nContent-Type: application/json\r\nContent-Length: "
                             f"{len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
            elif mode == "hang":
                await asyncio.sleep(3600)
            elif mode == "garbage":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                             b"data: {not json\n\n")
            else:
                await self._forward(writer, method, path, headers, body, drop=mode == "drop")
            await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _forward(self, writer, method, path, headers, body, *, drop: bool) -> None:
        url = self.upstream + (path.split("/v1", 1)[1] if "/v1" in path else path)
        request = self._client.build_request(method, url, content=body,
                                             headers=[(k, v) for k, v in headers if k.lower() not in _HOP])
        response = await self._client.send(request, stream=True)
        try:
            head = [f"HTTP/1.1 {response.status_code} {response.reason_phrase}"]
            head += [f"{k}: {v}" for k, v in response.headers.items() if k.lower() not in _HOP]
            writer.write(("\r\n".join(head + ["Transfer-Encoding: chunked", "Connection: close", "", ""])).encode())
            n = 0
            async for chunk in response.aiter_raw():
                n += 1
                if drop and n > 2:
                    writer.transport.abort()  # cut the connection in the middle of the answer
                    return
                writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                await writer.drain()
            writer.write(b"0\r\n\r\n")
        finally:
            await response.aclose()


async def _read_request(reader: asyncio.StreamReader):
    head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
    method, path, _ = head[0].split(" ", 2)
    headers = [tuple(part.strip() for part in line.split(":", 1)) for line in head[1:] if line]
    lower = {k.lower(): v for k, v in headers}
    if "content-length" in lower:
        body = await reader.readexactly(int(lower["content-length"]))
    elif lower.get("transfer-encoding", "").lower() == "chunked":
        body = b""
        while (size := int((await reader.readline()).strip(), 16)) > 0:
            body += await reader.readexactly(size)
            await reader.readline()
        await reader.readline()
    else:
        body = b""
    return method, path, headers, body
