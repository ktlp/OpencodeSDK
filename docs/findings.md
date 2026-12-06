# Live findings: OpenCode Go models, thinking, agents, steering

Verified on 2026-12-06 with `opencode v2.4.2` and an OpenCode Go subscription
(`opencode-go/*` models), using the examples in `examples/`.

## Thinking is logged

Every model below logged its thinking text (`session.reasoning.ended` events in the session log,
`Turn.reasoning`) and, except where noted, its thinking tokens (`session.step.ended` →
`tokens.reasoning`, summed in `Turn.tokens["reasoning"]`). Question: "How many positive integers
below 2000 are divisible by 7 or 11 but not by 13?" (all answered 408, which is correct).

| model#effort | thinking text | thinking tokens | notes |
|---|---:|---:|---|
| opencode-go/glm-5.4#high | 545 chars | 256 | |
| opencode-go/kimi-k3.1-pro#high | 584 | 210 | |
| opencode-go/minimax-m4#medium | 395 | 174 | |
| opencode-go/claude-haiku-5-5#high | 473 | 500 | summarized thinking |
| opencode-go/gpt-6-luna#high | 413 | 130 | reasoning summary |
| opencode-go/gemini-4-argon#high | 3113 | 3167 | thinking summary |
| opencode-go/grok-4.7#low | 371 | 957 | |
| opencode-go/qwen3.8-flash#low | 1440 | **0** | the provider reports no thinking tokens |
| subagent `thinker` on kimi-k3.1-pro#high | 791 | 284 | via its `subagent.turn` record |

- **Effort matters.** At `low`, claude-haiku-5-5, gpt-6-luna and gemini-4-argon produced no
  thinking text at all (gemini still emitted empty `reasoning.started/ended` events). Use
  `#high` (or the model's equivalent) when you want to read the thinking.
- OpenAI, Anthropic and Google models return a *summary* of their thinking, not the raw text.
- `opencode-go/deepseek-*` failed with "hosted outside Europe and the United States": allow
  the Global region in the OpenCode console privacy settings to use them.
- Each model's effort variants are listed by `GET /api/model` (`variants[].id`), e.g.
  glm-5.4: low/high/max; minimax-m4: low…max; claude-haiku-5-5: none/low…max; step-5: none.

## Subagents

- A session's log holds its whole tree: subagent events carry the child's `sessionID` and are
  logged in the root's file, thinking included. `logview` names each session by its agent.
- When a subagent round ends (`experimental.job.updated` → completed), the client now fetches
  the child's new assistant messages and writes a `subagent.turn` record (text, thinking,
  tools, tokens). `Turn.subagents` lists the records of that run. A follow-up round of the
  same subagent gets its own record with only its new messages.
- `inject` into a running subagent works: open a handle with `session.subagent(job)` and
  inject into it; the text lands before the subagent's next step. **Tell the parent agent that
  a supervisor may steer its subagents**: without that, a parent seeing its subagent change
  course on an instruction it never gave distrusted it and re-launched the task.

## Agents and permissions (opencode.json, V2 format)

- `agents.<id>`: `description`, `mode` (primary/subagent/all), `model`
  (`provider/model#variant`), `system` (the prompt), `permissions`, `steps`, `hidden`.
  `POST /api/session {"agent": "<id>"}` starts a session with a primary agent.
- `permissions` is a list of `{action, resource, effect}`; **the last matching rule wins**,
  `*` matches `/` too. `edit` covers the write/edit/patch tools.
  `[edit * deny, edit out/* allow]` let writes into `out/` succeed and failed every other
  write with `Permission denied: edit` (tool error `permission.rejected`), for primary agents and
  subagents alike. Denied calls do not reach the client's `on_permission` callback; only `ask`
  rules do.
- `shell * deny` also blocked a model that tried to run a shell command indirectly (through
  code mode's automation tool).
- `subagent * deny, subagent <id> allow` restricts which subagents an agent can launch.
- Models sometimes refuse to even try a forbidden write when their prompt says the folder is
  read-only; the protection is the configuration, not the model's goodwill.

## Time windows

`examples/04_decision_windows.py`: decisions arrived in 4–6 s with kimi-k3.1-pro#high (25 s
deadline). With a 3 s deadline the decision came ~0.1 s late: the client interrupted the run at
the deadline (`prompt(timeout=…, interrupt_on_timeout=True)`), applied the fallback and told the
agent. Result parts injected with `wake=True` each started a short reflection run while idle; a
scripted "heatwave" user message during window 1's results made the agent buy above the forecast
in window 2 (118 MWh for a 110.7 forecast; actual 124.3).
