# opencode Python client — live MLflow tracing

Date: 2026-11-29. Builds on `2026-11-28-opencode-v2-migration-design.md` (branch
`feat/opencode-v2`); work goes on `feat/mlflow-tracing`, branched from it.

## Intent

The user wants to see what their agent runs did, including tool calls, thinking and
subagents, in the MLflow server they run (`infra/mlflow`, http://localhost:5000). They chose
**live**: a long run can be watched in the MLflow UI while it is still going, because they
inject into long runs. Subagents must be traced too.

## Goals

- One MLflow trace per run, streamed while the run happens, grouped by session.
- Inside it: model steps (thinking, text, tokens, cost), tool calls (input, output),
  subagents (their own steps and tools), injected items and auto-continue rounds.
- Trace totals (tokens, cost) that include subagents.
- Optional: `opencode-client[mlflow]`; without it nothing changes. JSONL logs stay as they are.

## Non-goals

- Tracing other clients' runs, or runs this client did not start.
- Replaying old JSONL logs into MLflow (possible later: the tracer consumes log records).
- Background shell jobs as separate spans (the tool call that started them is already a span).

## Anti-goals

- Tracing that breaks, slows or changes a run. A tracer failure is logged and ignored.
- Traces stuck `IN_PROGRESS` forever after the client stops waiting, a session is closed or
  the server dies.

## Verified (2026-11-29, mlflow-tracing 3.18.0 against the local server)

- Live: each span is exported when it ends (incremental export is the default for OSS);
  the trace shows `IN_PROGRESS` with finished spans ~5 s after they end (OTel batch delay).
  A span still running is not visible until it ends.
- `mlflow.start_span_no_context(name, span_type, parent_span, inputs, attributes, tags,
  metadata, start_time_ns)` and `span.end(outputs, attributes, status, end_time_ns)` work
  without contextvars (fits asyncio + event-driven building).
- Metadata `mlflow.trace.session` groups traces into a session. Span attributes
  `mlflow.chat.tokenUsage` `{input_tokens, output_tokens, total_tokens}` and
  `mlflow.llm.cost` `{input_cost, output_cost, total_cost}` are summed by MLflow into the
  trace's `mlflow.trace.tokenUsage` / `mlflow.trace.cost`, across all spans of the trace.
- `GET /api/3.0/mlflow/traces/{trace_id}` returns the trace info (state, metadata, tags).
- opencode 2.4.2 `subagent` tool: subagents **always run in the background** (no foreground
  mode). A follow-up (`subagent` called again with the child's `sessionID`) starts a new job
  on the same child session. Nesting is limited by `experimental.subagent_depth`
  (default 1 = no subagents of subagents). The parent's `session.tool.progress` for the call
  carries `metadata.sessionID` = the child session.
- Event names: `session.step.{started,ended,failed}`, `session.reasoning.ended{text}`,
  `session.text.ended{text}`, `session.tool.{input.started{name},called{input},
  progress{metadata},success{content,metadata},failed}`, `experimental.job.updated{info}`,
  `session.compaction.ended{text,tokens}`. All carry `created` (ms) and
  `data.assistantMessageID` where per-step.

## Approaches

1. **Tracer consumes the session's log records** (chosen). Every event and every client
   action (`inject.queued`, `auto_continue`, `turn`, ...) already goes through
   `SessionLog.write`. A sink on it feeds a pure `TraceBuilder`; a thin backend talks to
   MLflow. Testable without MLflow; could replay JSONL later.
2. Hooks sprinkled through `Session` methods: more coupling, duplicate bookkeeping.
3. Build traces at the end from message history: not live (the user chose live).

## Design

**Wiring.** `OpencodeServer.start(..., tracer=None)` / `connect(..., tracer=None)`; every
session of that server (forks included) is traced. `MlflowTracer(tracking_uri,
experiment="opencode")` (in `opencode_client.mlflow_tracer`, imports mlflow lazily; extra
`mlflow = ["mlflow-tracing>=3.18"]`). Each `Session` gets a `TraceBuilder(session_id,
backend)` attached as a sink of its `SessionLog`. `server.close()` flushes the tracer.

**New log records** (useful in JSONL too):
- `run.started {origin: prompt|inject|compact, id, text}` when a run is started by
  `prompt()`, `inject(wake=True)` on an idle session, or `compact()`.
- `closed {reason}` from `Session.close()` and when the server process exits.
- `turn {error}` also for timeouts (`client.timeout`) and non-RunError failures under
  `prompt()` (fixes a deferred minor; needed so traces end).
- `compact {error}` when compaction fails.

**Spans** (all times from opencode's `created`/`started` ms where available, else the
record's `ts`):
- **Run** (AGENT, named `prompt` / `inject` / `compact`): inputs `{text}`; outputs
  `{text, completed}` from `turn` (compact: summary text and tokens). Error → status
  ERROR with the error message. Trace metadata `mlflow.trace.session` = session id; a fork's
  traces get tag `opencode.fork_of` = parent session id.
- **Step** (LLM, named after the model id): from `step.started` to `step.ended`/`failed`;
  outputs `{reasoning, text}` (all `reasoning.ended`/`text.ended` of that
  assistantMessageID); attributes: agent, model, finish, raw opencode tokens,
  `mlflow.chat.tokenUsage` (input = tokens.input, output = tokens.output, total = sum),
  `mlflow.llm.cost` (total_cost = cost).
- **Tool** (TOOL, named after the tool): child of its step; inputs from `tool.called`;
  outputs content + metadata from `tool.success`; `tool.failed` → ERROR. A `subagent` call
  gets attribute `opencode.child_session` from its progress event.
- **Subagent** (AGENT, named `subagent: <description>`): one per subagent job (so a
  follow-up round is a second span on the same child session). Starts when the job is
  running, ends when it is not; status OK if `completed`, else ERROR. Inputs: `agent` and
  `prompt` from the launching tool call. Outputs: the child's last text. Attributes:
  child session, job id, agent. Parent: the run span if launched by the root session, else
  the subagent span of the session that launched it (nesting). Not nested under the tool
  call, which ends the moment it launches the child. The child's steps and tools nest under
  its subagent span; with none open (e.g. a missed job start), under the run.
- **Markers** (span events on the run, at the record's time): `inject.queued`
  `{id, text, wake}`, `inject.delivered {id}`, `auto_continue {attempt, message}`.
- Records outside a run (e.g. an inject without wake while idle) are not traced.

**Ending.** `turn` / `compact` end the run; spans still open under it are ended first
with ERROR "unfinished". `closed` ends everything with ERROR (reason). A new `run.started`
while a run is still open ends the old one with ERROR "superseded" (safety net).

**Failure handling (my call).** `MlflowTracer(...)` raises at construction if the server
is unreachable or the experiment cannot be set (misconfiguration shows up immediately).
During runs, any exception from the builder or backend is caught in the sink and written to
the JSONL file as `tracer.error`; export problems stay in MLflow's background exporter.
mlflow's tracking URI is process-global: one MLflow destination per process.

## Testing

- Unit: `TraceBuilder` fed hand-built records mirroring the verified event shapes, against an
  in-memory fake backend: runs, steps (reasoning/text/tokens/cost), tools (success/failure),
  markers, ending rules, and subagents (span + steps, follow-up round = second span, nested
  subagent, failed subagent, tool→child attribute). Session tests for the new records and
  the sink's error isolation.
- `mlflow` marker: synthetic records through a real `MlflowTracer` to the local server,
  read back (state, session metadata, token/cost totals, span tree). No model needed.
- Integration (ChatGPT quota): a real prompt that launches a subagent; read the trace back.

## Left to the builder

Span naming details beyond the above, attribute key names under `opencode.*`, how the fake
backend records calls.
