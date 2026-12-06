"""Small helpers shared by the examples (not part of the library)."""
from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import AsyncIterator

# Models are `provider/model#variant`; the variant is the reasoning effort. OpenCode Go models by
# default (an OpenCode Go subscription); set the variables to use others, e.g. opencode/big-pickle.
MODEL = os.environ.get("OPENCODE_MODEL", "opencode-go/glm-5.4#low")  # fast, for routine steps
THINKING_MODEL = os.environ.get("OPENCODE_THINKING_MODEL", "opencode-go/kimi-k3.1-pro#high")  # shows its thinking


def workspace(name: str) -> tuple[Path, Path]:
    """A fresh <tmp>/opencode-<name>-xxxx/ with work/ (the agent's project directory: it runs
    commands there, never in this repo) and logs/ (one <session id>.jsonl per session)."""
    base = Path(tempfile.mkdtemp(prefix=f"opencode-{name}-"))
    (base / "work").mkdir()
    (base / "logs").mkdir()
    return base / "work", base / "logs"


_START = time.monotonic()


def say(*parts: object) -> None:
    """Print with the seconds since the example started."""
    print(f"[{time.monotonic() - _START:6.1f}s]", *parts, flush=True)


def tracer_from_env():
    """An MlflowTracer when MLFLOW_TRACKING_URI is set (every run is then traced live), else None."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return None
    from opencode_client import MlflowTracer

    return MlflowTracer(uri, experiment="opencode-examples")


async def stdin_lines() -> AsyncIterator[str]:
    """Lines typed in the terminal, as they come (nothing when stdin is not a terminal)."""
    if not sys.stdin.isatty():
        return
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            return
        if line.strip():
            yield line.strip()


def snapshot(root: Path, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """Path -> content hash of every file under root (except under the `skip` folders)."""
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and not any(rel == s or rel.startswith(s.rstrip("/") + "/") for s in skip):
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))


def denied_tool_calls(log_records: list[dict]) -> list[str]:
    """`session: tool error` for every tool call the permissions rejected."""
    out = []
    for r in log_records:
        e = r.get("event") or {}
        data = e.get("data") or {}
        if e.get("type") == "session.tool.failed" and (data.get("error") or {}).get("type") == "permission.rejected":
            out.append(f"{data.get('sessionID')}: {data['error'].get('message')}")
        elif e.get("type") == "session.tool.success":
            text = " ".join(c.get("text", "") for c in data.get("content") or [] if isinstance(c, dict))
            if "Permission denied" in text:
                out.append(f"{data.get('sessionID')}: {text[:120]}")
    return out
