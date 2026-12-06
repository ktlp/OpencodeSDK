"""The result of a run: assistant messages folded into text, reasoning, tool calls and usage."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


class RunError(Exception):
    def __init__(self, error: dict) -> None:
        super().__init__(error.get("message") or error.get("type") or str(error))
        self.error = error


def _add_tokens(acc: dict, tokens: dict) -> None:
    for k, v in tokens.items():
        if isinstance(v, dict):
            _add_tokens(acc.setdefault(k, {}), v)
        elif isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v


@dataclass
class Turn:
    message_ids: list[str]
    text: str
    reasoning: str
    tool_calls: list[dict]
    tokens: dict
    cost: float
    completed: bool = True
    messages: list[dict] = field(repr=False, default_factory=list)
    subagents: list[dict] = field(repr=False, default_factory=list)  # subagent.turn records of this run

    @classmethod
    def from_messages(cls, messages: list[dict], *, completed: bool = True) -> "Turn":
        assistant = sorted((m for m in messages if m.get("type") == "assistant"),
                           key=lambda m: (m.get("time") or {}).get("created", 0))
        text, reasoning, tools = [], [], []
        tokens: dict = {}
        cost = 0.0
        for m in assistant:
            cost += m.get("cost") or 0
            _add_tokens(tokens, m.get("tokens") or {})
            for item in m.get("content") or []:
                kind = item.get("type")
                if kind == "text" and item.get("text"):
                    text.append(item["text"])
                elif kind == "reasoning" and item.get("text"):
                    reasoning.append(item["text"])
                elif kind == "tool":
                    state = item.get("state") or {}
                    tools.append({"id": item.get("id"), "name": item.get("name"),
                                  "status": state.get("status"), "input": state.get("input")})
        return cls(
            message_ids=[m["id"] for m in assistant],
            text="\n".join(text),
            reasoning="\n".join(reasoning),
            tool_calls=tools,
            tokens=tokens,
            cost=cost,
            completed=completed,
            messages=assistant,
        )

    def to_record(self) -> dict:
        record = asdict(self)
        record.pop("subagents")  # each one is its own subagent.turn record
        return record
