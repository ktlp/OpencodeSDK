"""Check that thinking is logged: for several models, and for a subagent.

    uv run python examples/02_thinking_check.py
    uv run python examples/02_thinking_check.py opencode-go/glm-5.4#high opencode-go/qwen3.8-flash#low

For each model (`provider/model#variant`, the variant is the effort) it asks the same reasoning
question in its own session, in parallel. Then a `lead` agent delegates the question to a
`thinker` subagent running the thinking model. For every session it reports what the log holds:
the thinking text (`session.reasoning.ended` events), the thinking tokens (`session.step.ended`),
and for the subagent its `subagent.turn` record. Thinking needs effort: most models think
little or not at all at `low`/`none`, and some show only a summary of it.
"""
import asyncio
import re
import sys

from _common import MODEL, THINKING_MODEL, say, tracer_from_env, workspace

from opencode_client import Agent, OpencodeServer, RunError, may_launch, read_only, write_config
from opencode_client.logview import load, thinking

MODELS = sys.argv[1:] or [
    "opencode-go/glm-5.4#high",
    "opencode-go/kimi-k3.1-pro#high",
    "opencode-go/minimax-m4#medium",
    "opencode-go/claude-haiku-5-5#high",
    "opencode-go/gpt-6-luna#high",
    "opencode-go/gemini-4-argon#high",
    "opencode-go/grok-4.7#low",
    "opencode-go/qwen3.8-flash#low",
]
def last_number(text: str | None) -> str:
    numbers = re.findall(r"\d+", text or "")
    return numbers[-1] if numbers else "-"


QUESTION = ("How many positive integers below 2000 are divisible by 7 or 11 but not by 13? "
            "Reason carefully, then give just the number.")


async def ask(server: OpencodeServer, model: str) -> dict:
    session = await server.session(model=model)
    try:
        turn = await session.prompt(QUESTION, timeout=300)
    except (RunError, TimeoutError) as e:
        return {"who": model, "error": str(e)[:90]}
    logged = thinking(load(session.log.path), session.log.path).get(session.id, {})
    return {"who": model, "answer": last_number(turn.text), "turn_chars": len(turn.reasoning),
            "turn_tokens": turn.tokens.get("reasoning", 0), "log_blocks": logged.get("blocks", 0),
            "log_chars": logged.get("chars", 0)}


async def ask_subagent(server: OpencodeServer) -> list[dict]:
    session = await server.session(agent="lead")
    turn = await session.prompt(f"Ask the thinker subagent this question and relay its answer: {QUESTION}",
                                timeout=400)
    stats = thinking(load(session.log.path), session.log.path)
    rows = []
    for record in turn.subagents:  # one subagent.turn record per subagent round
        logged = stats.get(record["child"], {})
        rows.append({"who": f"subagent {record['agent']} ({', '.join(logged.get('models', []))})",
                     "answer": last_number(record.get("text")),
                     "turn_chars": len(record.get("reasoning") or ""),
                     "turn_tokens": (record.get("tokens") or {}).get("reasoning", 0),
                     "log_blocks": logged.get("blocks", 0), "log_chars": logged.get("chars", 0)})
    say("subagent log:", session.log.path)
    return rows or [{"who": "subagent", "error": "no subagent round was logged"}]


async def main() -> None:
    work, logs = workspace("thinking")
    write_config(work, [
        Agent("lead", "Delegates questions", mode="primary", model=MODEL,
              permissions=read_only() + may_launch("thinker")),
        Agent("thinker", "Answers hard questions carefully", model=THINKING_MODEL, permissions=read_only(),
              prompt="Think the question through step by step, then answer with just the result."),
    ])
    async with await OpencodeServer.start(directory=work, log_dir=logs, tracer=tracer_from_env()) as server:
        say(f"asking {len(MODELS)} models and one subagent ...")
        results = await asyncio.gather(*(ask(server, m) for m in MODELS), ask_subagent(server))
    rows = list(results[:-1]) + results[-1]
    print(f"\n{'model / session':<52} {'answer':>8} {'thinking in Turn':>17} {'in log':>14}  verdict")
    for r in rows:
        if "error" in r:
            print(f"{r['who']:<52} error: {r['error']}")
            continue
        ok = r["log_chars"] > 0
        print(f"{r['who'][:52]:<52} {r['answer']:>8} {r['turn_chars']:>6} ch {r['turn_tokens']:>5} tok "
              f"{r['log_blocks']:>3} bl {r['log_chars']:>5} ch  {'thinking logged' if ok else 'no thinking text'}")
    print(f"\nlogs: {logs}   (uv run python -m opencode_client.logview <file>)")


if __name__ == "__main__":
    asyncio.run(main())
