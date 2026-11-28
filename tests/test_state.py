from opencode_client.state import TreeState

R, C = "ses_root", "ses_child"


def ev(t, sid=R, **data):
    return {"type": t, "data": {"sessionID": sid, **data}}


def job(status, sid=R, kind="subagent", jid="job_1", child=C):
    info = {"kind": kind, "id": jid, "sessionID": sid, "status": status, "time": {"started": 1}}
    if kind == "subagent":
        info |= {"childSessionID": child, "agent": "general", "description": "d"}
    return {"type": "experimental.job.updated", "data": {"info": info}}


BG_RESULT = {"type": "synthetic", "payload": {"text": '<background-result kind="subagent" sessionID="ses_child">done'}}
FORK_NOTICE = {"type": "synthetic", "payload": {"text": "<fork-notice>\nThis conversation is a fork"}}


def test_inbox_items_that_do_not_wake_are_ignored():
    # verified: a fork starts with a synthetic fork-notice waiting in its inbox; it does not start a run
    s = TreeState(R)
    s.apply(ev("session.inbox.enqueued", inboxID="msg_fork_notice", item=FORK_NOTICE))
    s.apply(ev("session.inbox.enqueued", inboxID="msg_tui", item={"type": "user", "payload": {"text": "x"}}))
    assert s.idle
    s.apply(ev("session.inbox.enqueued", inboxID="msg_c", item={"type": "compaction", "payload": {}}))
    assert not s.idle
    s.reset(active=False, jobs=[], inbox=[{"id": "msg_fork_notice", **FORK_NOTICE}, {"id": "msg_bg", **BG_RESULT}])
    assert s.pending == {"msg_bg"}


def test_prompt_lifecycle():
    s = TreeState(R)
    assert s.idle
    s.expect("msg_p", wake=True)
    assert not s.idle  # busy before any event arrives
    s.apply(ev("session.inbox.enqueued", inboxID="msg_p"))
    s.apply(ev("session.execution.started"))
    assert s.apply(ev("session.inbox.delivered", inboxID="msg_p")) == [("inbox.delivered", {"inboxID": "msg_p"})]
    assert not s.idle
    s.apply(ev("session.execution.succeeded"))
    assert s.idle and s.session_idle


def test_background_result_pending_keeps_tree_busy():
    # verified order: enqueued(background-result) -> job completed -> execution.started
    s = TreeState(R)
    s.apply(ev("session.execution.started"))
    assert s.apply(job("running")) == [("job.started", job("running")["data"]["info"])]
    assert C in s.sessions
    s.apply(ev("session.execution.succeeded"))
    assert s.session_idle and not s.idle
    s.apply(ev("session.inbox.enqueued", inboxID="msg_bg", item=BG_RESULT))
    [(kind, _)] = s.apply(job("completed"))
    assert kind == "job.ended"
    assert not s.idle  # result still waiting to wake the parent
    s.apply(ev("session.execution.started"))
    s.apply(ev("session.inbox.delivered", inboxID="msg_bg"))
    s.apply(ev("session.execution.succeeded"))
    assert s.idle


def test_quiet_inject_does_not_block_idle():
    s = TreeState(R)
    s.expect("msg_q", wake=False)
    s.apply(ev("session.inbox.enqueued", inboxID="msg_q"))
    assert s.idle


def test_grandchild_jobs_count():
    s = TreeState(R)
    s.apply({"type": "session.created", "data": {"sessionID": C, "parentID": R}})
    s.apply(job("running", sid=C, kind="shell", jid="sh_1"))
    assert not s.idle and s.involves(ev("session.step.started", sid=C))
    assert not s.involves(ev("session.step.started", sid="ses_other"))
    s.apply(job("completed", sid=C, kind="shell", jid="sh_1"))
    assert s.idle


def test_foreign_jobs_ignored():
    s = TreeState(R)
    assert s.apply(job("running", sid="ses_other")) == [] and s.idle


def test_reset_rebuilds_tree_and_pending():
    s = TreeState(R)
    s.expect("msg_q", wake=False)
    running_child_shell = job("running", sid=C, kind="shell", jid="sh_1")["data"]["info"]
    sub = job("running")["data"]["info"]
    s.reset(active=False, jobs=[running_child_shell, sub],
            inbox=[{"id": "msg_q", "type": "user"}, {"id": "msg_bg", **BG_RESULT}])
    assert C in s.sessions and set(s.jobs) == {"job_1", "sh_1"}
    assert s.pending == {"msg_bg"} and s.quiet == {"msg_q"} and not s.running
