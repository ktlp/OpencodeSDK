"""Read a session log (<log_dir>/<session id>.jsonl) as a timeline, thinking included.

    python -m opencode_client.logview logs/ses_123.jsonl              # timeline, root and subagents
    python -m opencode_client.logview logs/ses_123.jsonl --summary    # thinking per session only
    python -m opencode_client.logview logs/ses_123.jsonl --full       # do not shorten long texts

One log holds the whole session tree: the root session's events and those of every subagent it
started (recursively), plus the client's own records (run.started, inject.*, subagent.turn, turn, ...).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable


def load(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _events(records: Iterable[dict]) -> Iterable[dict]:
    for r in records:
        if r.get("kind") == "event":
            yield r.get("event") or {}


def _root(records: list[dict], path: str | Path | None) -> str | None:
    if path is not None and Path(path).stem.startswith("ses_"):
        return Path(path).stem
    counts: dict[str, int] = defaultdict(int)
    for e in _events(records):
        sid = (e.get("data") or {}).get("sessionID")
        if sid:
            counts[sid] += 1
    return max(counts, key=counts.get) if counts else None


def session_names(records: list[dict], root: str | None = None) -> dict[str, str]:
    """Session id -> a readable name: `root` or the agent of the subagent (`analyst`, `analyst#2`)."""
    names: dict[str, str] = {}
    agents: dict[str, str] = {}
    for e in _events(records):
        data = e.get("data") or {}
        if e.get("type") == "experimental.job.updated":
            info = data.get("info") or {}
            if info.get("childSessionID") and info.get("agent"):
                agents.setdefault(info["childSessionID"], info["agent"])
        elif e.get("type") == "session.created" and data.get("sessionID") and data.get("agent"):
            agents.setdefault(data["sessionID"], data["agent"])
        elif e.get("type") == "session.step.started" and data.get("sessionID") and data.get("agent"):
            agents.setdefault(data["sessionID"], data["agent"])
    used: dict[str, int] = defaultdict(int)
    for sid, agent in agents.items():
        if sid == root:
            names[sid] = f"root ({agent})"
            continue
        used[agent] += 1
        names[sid] = agent if used[agent] == 1 else f"{agent}#{used[agent]}"
    if root:
        names.setdefault(root, "root")
    return names


def _model(data: dict) -> str | None:
    model = data.get("model") or {}
    if not model:
        return None
    return f"{model.get('providerID')}/{model.get('id')}" + (f"#{model['variant']}" if model.get("variant") else "")


def thinking(records: list[dict], path: str | Path | None = None) -> dict[str, dict]:
    """Per session: how much the model(s) thought. Keys: name, models, steps, blocks (thinking
    blocks with text), chars (thinking text length), reasoning_tokens, output_tokens."""
    root = _root(records, path)
    names = session_names(records, root)
    out: dict[str, dict] = {}

    def entry(sid: str) -> dict:
        return out.setdefault(sid, {"name": names.get(sid, sid), "models": [], "steps": 0, "blocks": 0,
                                    "chars": 0, "reasoning_tokens": 0, "output_tokens": 0})

    for e in _events(records):
        data = e.get("data") or {}
        sid = data.get("sessionID")
        if not sid:
            continue
        etype = e.get("type")
        if etype == "session.step.started":
            s = entry(sid)
            model = _model(data)
            if model and model not in s["models"]:
                s["models"].append(model)
        elif etype == "session.step.ended":
            s = entry(sid)
            s["steps"] += 1
            tokens = data.get("tokens") or {}
            s["reasoning_tokens"] += tokens.get("reasoning") or 0
            s["output_tokens"] += tokens.get("output") or 0
        elif etype == "session.reasoning.ended" and (data.get("text") or "").strip():
            s = entry(sid)
            s["blocks"] += 1
            s["chars"] += len(data["text"])
    return out


def _short(text: str | None, limit: int | None) -> str:
    text = " ".join(str(text or "").split())
    return text if limit is None or len(text) <= limit else text[: limit - 1] + "…"


def timeline(records: list[dict], path: str | Path | None = None, *, limit: int | None = 300,
             show_thinking: bool = True) -> list[str]:
    """Readable lines: `+12.3s  analyst   [thinking] ...`."""
    root = _root(records, path)
    names = session_names(records, root)
    width = max([len(n) for n in names.values()] + [4])
    lines: list[str] = []
    start: float | None = None
    tool_names: dict[str, str] = {}

    def at(record: dict) -> str:
        nonlocal start
        try:
            t = datetime.fromisoformat(record["ts"]).timestamp()
        except (KeyError, TypeError, ValueError):
            return "        "
        start = t if start is None else start
        return f"+{t - start:6.1f}s"

    def add(record: dict, who: str | None, tag: str, text: str = "") -> None:
        lines.append(f"{at(record)}  {(who or '').ljust(width)}  [{tag}] {text}".rstrip())

    for r in records:
        kind = r.get("kind")
        if kind == "event":
            e = r.get("event") or {}
            data = e.get("data") or {}
            etype = e.get("type")
            who = names.get(data.get("sessionID"), data.get("sessionID"))
            if etype == "session.step.started":
                add(r, who, "step", f"agent={data.get('agent')} model={_model(data)}")
            elif etype == "session.reasoning.ended" and show_thinking and (data.get("text") or "").strip():
                add(r, who, "thinking", _short(data["text"], limit))
            elif etype == "session.text.ended" and (data.get("text") or "").strip():
                add(r, who, "text", _short(data["text"], limit))
            elif etype == "session.tool.called":
                name = tool_names[data.get("id")] = data.get("name") or tool_names.get(data.get("id")) or "?"
                add(r, who, "tool", f"{name} {_short(json.dumps(data.get('input'), ensure_ascii=False), limit)}")
            elif etype == "session.tool.input.started":
                tool_names[data.get("id")] = data.get("name") or "?"
            elif etype == "session.tool.success":
                content = " ".join(c.get("text", "") for c in data.get("content") or [] if isinstance(c, dict))
                add(r, who, "tool ok", f"{tool_names.get(data.get('id'), '')}: {_short(content, limit)}")
            elif etype == "session.tool.failed":
                err = data.get("error") or {}
                add(r, who, "tool failed", f"{tool_names.get(data.get('id'), '')}: {err.get('message') or err}")
            elif etype == "session.step.ended":
                tokens = data.get("tokens") or {}
                add(r, who, "step end", f"{data.get('finish')} out={tokens.get('output')} "
                                        f"thinking={tokens.get('reasoning')}")
            elif etype in ("session.execution.failed", "session.step.failed"):
                add(r, who, etype.split(".", 1)[1], _short(json.dumps(data.get("error")), limit))
            elif etype == "session.execution.interrupted":
                add(r, who, "interrupted")
        elif kind == "run.started":
            add(r, names.get(root), f"run {r.get('origin')}", _short(r.get("text"), limit))
        elif kind == "inject.queued":
            add(r, names.get(root), "inject", _short(r.get("text"), limit)
                + ("  (interrupt)" if r.get("interrupt") else "") + ("  (wake)" if r.get("wake") else ""))
        elif kind == "inject.delivered":
            add(r, names.get(root), "inject delivered", r.get("id", ""))
        elif kind in ("background.started", "background.ended"):
            job = r.get("job") or {}
            child = names.get(job.get("childSessionID"), job.get("agent") or job.get("kind"))
            add(r, child, f"subagent {kind.split('.')[1]}",
                f"{job.get('status')}: {_short(job.get('description'), limit)}")
        elif kind == "subagent.turn":
            who = names.get(r.get("child"), r.get("agent"))
            if r.get("error"):
                add(r, who, "subagent turn", f"error {r['error']}")
            else:
                tokens = r.get("tokens") or {}
                add(r, who, "subagent turn", f"thinking={len(r.get('reasoning') or '')} chars/"
                                             f"{tokens.get('reasoning', 0)} tokens, tools={len(r.get('tool_calls') or [])}: "
                                             f"{_short(r.get('text'), limit)}")
        elif kind == "turn":
            if r.get("error"):
                add(r, names.get(root), "turn", f"error {r['error']}")
            else:
                tokens = r.get("tokens") or {}
                add(r, names.get(root), "turn", f"tokens in={tokens.get('input')} out={tokens.get('output')} "
                                                f"thinking={tokens.get('reasoning')} completed={r.get('completed')}")
        elif kind in ("interrupt", "auto_continue", "permission", "compact", "fork", "closed",
                      "interrupt.failed", "inject.failed", "auto_continue.error", "background.callback_error",
                      "tracer.error"):
            detail = {k: v for k, v in r.items() if k not in ("ts", "kind")}
            add(r, names.get(root), kind, _short(json.dumps(detail, ensure_ascii=False, default=str), limit))
    return lines


def summary_lines(records: list[dict], path: str | Path | None = None) -> list[str]:
    rows = thinking(records, path)
    out = [f"{'session':<22} {'models':<44} {'steps':>5} {'blocks':>6} {'chars':>7} {'think tok':>9} {'out tok':>8}"]
    for sid, s in rows.items():
        out.append(f"{s['name'][:22]:<22} {', '.join(s['models'])[:44]:<44} {s['steps']:>5} {s['blocks']:>6} "
                   f"{s['chars']:>7} {s['reasoning_tokens']:>9} {s['output_tokens']:>8}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m opencode_client.logview", description=__doc__.split("\n")[0])
    parser.add_argument("log", help="a <session id>.jsonl log file")
    parser.add_argument("--summary", action="store_true", help="only the thinking summary per session")
    parser.add_argument("--full", action="store_true", help="do not shorten long texts")
    parser.add_argument("--no-thinking", action="store_true", help="leave thinking out of the timeline")
    args = parser.parse_args(argv)
    records = load(args.log)
    if not args.summary:
        for line in timeline(records, args.log, limit=None if args.full else 300,
                             show_thinking=not args.no_thinking):
            print(line)
        print()
    for line in summary_lines(records, args.log):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
