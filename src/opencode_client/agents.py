"""Define opencode agents (prompt, model + effort, permissions) in Python and write opencode.json.

    from opencode_client.agents import Agent, may_launch, no_shell, write_config, write_only_in

    write_config(workdir, [
        Agent("lead", "Plans the work and delegates it", mode="primary",
              model="opencode-go/glm-5.4#low",
              permissions=write_only_in("reports") + may_launch("researcher")),
        Agent("researcher", "Reads the sources and answers questions", prompt="You are ...",
              model="opencode-go/kimi-k3.1-pro#high", permissions=read_only()),
    ])
    session = await server.session(agent="lead")

Models are `provider/model#variant`; the variant is the reasoning effort (`low`, `high`, `max`, ...
depending on the model: `GET /api/model` lists each model's variants). Permission rules are
checked in order and the last matching rule wins, so each helper starts with a broad rule and
adds its exceptions after it. Verified on OpenCode 2.4.2: a denied edit or shell call fails with
"Permission denied: ..." and the agent carries on.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Effect = Literal["allow", "deny", "ask"]


def rule(action: str, resource: str = "*", effect: Effect = "allow") -> dict:
    """One permission rule. action: edit (covers write/patch), shell, read, glob, grep, webfetch,
    websearch, subagent, external_directory, ... resource: a path, command or agent id (`*` wildcard)."""
    return {"action": action, "resource": resource, "effect": effect}


def read_only() -> list[dict]:
    """No file edits and no shell (a shell command could write files); reading stays allowed."""
    return [rule("edit", "*", "deny"), rule("shell", "*", "deny")]


def write_only_in(*folders: str) -> list[dict]:
    """Edits only inside these folders (relative to the project directory), none elsewhere."""
    return [rule("edit", "*", "deny")] + [rule("edit", f"{f.strip('/')}/*", "allow") for f in folders]


def no_shell() -> list[dict]:
    return [rule("shell", "*", "deny")]


def no_outside_access() -> list[dict]:
    """No reading or writing outside the project directory."""
    return [rule("external_directory", "*", "deny")]


def may_launch(*agents: str) -> list[dict]:
    """Launch only these subagents (none when empty)."""
    return [rule("subagent", "*", "deny")] + [rule("subagent", a, "allow") for a in agents]


@dataclass
class Agent:
    """An opencode agent. mode="subagent" agents are launched by other agents (always in the
    background); mode="primary" agents run sessions: `server.session(agent=name)`."""

    name: str
    description: str
    prompt: str | None = None  # the agent's system prompt (replaces the provider's base prompt)
    model: str | None = None  # provider/model#variant; a subagent without one uses its parent's model
    mode: Literal["primary", "subagent", "all"] = "subagent"
    permissions: list[dict] = field(default_factory=list)
    steps: int | None = None  # at most this many model steps per round
    hidden: bool = False

    def to_config(self) -> dict:
        config: dict = {"description": self.description, "mode": self.mode}
        if self.prompt:
            config["system"] = self.prompt
        if self.model:
            config["model"] = self.model
        if self.permissions:
            config["permissions"] = list(self.permissions)
        if self.steps:
            config["steps"] = self.steps
        if self.hidden:
            config["hidden"] = True
        return config


def config(agents: list[Agent], *, permissions: list[dict] | None = None,
           subagent_depth: int | None = None, extra: dict | None = None) -> dict:
    """The opencode.json content for these agents. permissions apply to every agent (before the
    agent's own rules); subagent_depth > 1 lets subagents start their own subagents."""
    names = [a.name for a in agents]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate agent names: {names}")
    out: dict = {"$schema": "https://opencode.ai/config.json", "agents": {a.name: a.to_config() for a in agents}}
    if permissions:
        out["permissions"] = list(permissions)
    if subagent_depth is not None:
        out["experimental"] = {"subagent_depth": subagent_depth}
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def write_config(directory: str | Path, agents: list[Agent], **kwargs) -> Path:
    """Write <directory>/opencode.json (replacing it). Start the server in `directory` afterwards:
    opencode reads its config when it starts."""
    path = Path(directory) / "opencode.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config(agents, **kwargs), indent=2) + "\n", encoding="utf-8")
    return path
