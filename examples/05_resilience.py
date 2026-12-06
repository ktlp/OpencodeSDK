"""Resilience: the agent finishes its work while model calls fail and the server crashes.

    uv run python examples/05_resilience.py                          # ~30% of model calls fail
    uv run python examples/05_resilience.py --fault-rate 0.5 --kill-every 60

A lead agent writes one file per planet, delegating each to a writer subagent. Both run the
primary model through a local proxy that breaks a share of the requests on purpose: server
errors, rate limits, connections cut mid-answer, requests that hang, auth failures, malformed
answers. On top of that, `opencode serve` is killed every `--kill-every` seconds.

Two layers keep the agent going:
- OpenCode retries transient errors itself (5xx, 429, dropped connections, timeouts);
- the session's `Resilience` policy handles the rest: a failed run is continued after a backoff,
  then on the fallback model; errors a retry cannot fix switch model at once; a hung request is
  interrupted after `stall_timeout`; a failed subagent is revived; a crashed server is restarted
  and the run continued. The policy never gives up (forever=True).
The script prints every fault and recovery, then checks that all the files were written.
"""
import argparse
import asyncio
import os
import signal
from collections import Counter

from _common import say, workspace
from _fault_proxy import FaultProxy

from opencode_client import Agent, OpencodeServer, Resilience, may_launch, write_config, write_only_in

PRIMARY = os.environ.get("OPENCODE_MODEL", "opencode-go/glm-5.4#low")  # routed through the fault proxy
FALLBACK = os.environ.get("OPENCODE_FALLBACK_MODEL", "opencode-go/minimax-m4#low")
UPSTREAM = os.environ.get("OPENCODE_UPSTREAM", "https://opencode.ai/inference/go/openai/v1")  # PRIMARY's API
PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter"]

LEAD = (f"You coordinate a writer. For each planet, in this order: {', '.join(PLANETS)}: launch the `writer` "
        "subagent for that one planet, wait for its report, then go on with the next. Never do the writing "
        "yourself. When all planets are done, reply DONE.")
WRITER = ("You are given one planet. Run `sleep 2` with your shell tool, then write out/<planet>.md (lower case "
          "name) with a `# <Planet>` title and two sentences about it. Reply with the file name.")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fault-rate", type=float, default=0.3, help="share of model requests that fail")
    parser.add_argument("--kill-every", type=float, default=90, help="seconds between server kills (0: never)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    proxy = await FaultProxy(UPSTREAM, rate=args.fault_rate, seed=args.seed,
                             on_fault=lambda mode: say(f"  fault injected: {mode}")).start()
    provider, model_id = PRIMARY.split("#")[0].split("/", 1)
    work, logs = workspace("resilience")
    write_config(work, [
        Agent("lead", "Coordinates the writer", prompt=LEAD, model=PRIMARY, mode="primary",
              permissions=write_only_in("out") + may_launch("writer")),
        Agent("writer", "Writes one planet file", prompt=WRITER, model=PRIMARY, permissions=write_only_in("out")),
    ], extra={"providers": {provider: {"models": {model_id: {"settings": {"baseURL": proxy.base_url}}}}}})

    recoveries: Counter = Counter()

    def on_failure(record: dict) -> None:
        recoveries[record["action"]] += 1
        who = f"subagent {record.get('agent')}" if record.get("subagent") else "lead"
        error = record.get("error") or {}
        say(f"  recovering {who}: {error.get('type')} -> {record['action']}"
            f"{' on ' + record['model'] if record.get('model') else ''} in {record.get('wait', 0):.0f}s")

    policy = Resilience(fallback_models=[FALLBACK], attempts=2, backoff=3, stall_timeout=30, on_failure=on_failure)
    async with await OpencodeServer.start(directory=work, log_dir=logs) as server:
        async def kill_now_and_then() -> None:
            while args.kill_every > 0:
                await asyncio.sleep(args.kill_every)
                say("  killing opencode serve")
                os.kill(server.proc.pid, signal.SIGKILL)

        killer = asyncio.create_task(kill_now_and_then())
        session = await server.session(agent="lead", resilience=policy)
        say(f"primary {PRIMARY} (through the fault proxy, {args.fault_rate:.0%} of requests fail), "
            f"fallback {FALLBACK}")
        try:
            turn = await session.prompt("Start.", timeout=3600)
        finally:
            killer.cancel()
            await proxy.close()
        say("lead:", turn.text.strip().splitlines()[-1][:120])

    written = sorted(p.name for p in (work / "out").glob("*.md")) if (work / "out").exists() else []
    missing = [p for p in PLANETS if f"{p.lower()}.md" not in written]
    print(f"\nmodel requests: {sum(proxy.counts.values())}, faults injected: "
          f"{dict((k, v) for k, v in proxy.counts.items() if k != 'ok')}")
    print(f"recoveries by the client: {dict(recoveries)}; server restarts: {server.restarts}")
    print(f"files: {written}; missing: {missing or 'none'}")
    print(f"log: {session.log.path}")


if __name__ == "__main__":
    asyncio.run(main())
