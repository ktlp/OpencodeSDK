"""Pure state of one session tree, driven by OpenCode 2 events.

The tree is the root session plus every subagent session started from it (recursively).
It is idle only when the root is not running, no background job of the tree is running,
and no inbox item that would wake the root is waiting. The last condition matters because
a finished background job enqueues its result before reporting "completed", and the root
wakes only after that.
"""
from __future__ import annotations

Transition = tuple[str, dict]

_ROOT_DONE = {"session.execution.succeeded", "session.execution.failed", "session.execution.interrupted"}


class TreeState:
    def __init__(self, root: str) -> None:
        self.root = root
        self.sessions: set[str] = {root}
        self.running = False
        self.jobs: dict[str, dict] = {}
        self.pending: set[str] = set()  # wake-capable inbox items of the root
        self.quiet: set[str] = set()  # items we sent with resume=False: they wait without waking

    @property
    def session_idle(self) -> bool:
        return not self.running and not self.pending

    @property
    def idle(self) -> bool:
        return self.session_idle and not self.jobs

    def involves(self, event: dict) -> bool:
        data = event.get("data") or {}
        if not isinstance(data, dict):
            return False
        if data.get("sessionID") in self.sessions:
            return True
        if event.get("type") == "session.created" and data.get("parentID") in self.sessions:
            return True
        info = data.get("info")
        return isinstance(info, dict) and info.get("sessionID") in self.sessions

    def expect(self, message_id: str, *, wake: bool) -> None:
        (self.pending if wake else self.quiet).add(message_id)

    def forget(self, message_id: str) -> None:
        self.pending.discard(message_id)
        self.quiet.discard(message_id)

    def apply(self, event: dict) -> list[Transition]:
        etype = event.get("type")
        data = event.get("data") or {}
        if not isinstance(data, dict):
            return []
        sid = data.get("sessionID")
        out: list[Transition] = []

        if etype == "session.created":
            parent = data.get("parentID")
            if parent in self.sessions and sid and sid not in self.sessions:
                self.sessions.add(sid)
                out.append(("child.added", {"sessionID": sid, "parentID": parent}))
        elif etype == "experimental.job.updated":
            out.extend(self._apply_job(data.get("info") or {}))
        elif sid == self.root:
            if etype == "session.execution.started":
                self.running = True
            elif etype in _ROOT_DONE:
                self.running = False
            elif etype == "session.inbox.enqueued":
                inbox_id = data.get("inboxID")
                if inbox_id and inbox_id not in self.quiet:
                    self.pending.add(inbox_id)
            elif etype == "session.inbox.delivered":
                inbox_id = data.get("inboxID")
                self.forget(inbox_id)
                out.append(("inbox.delivered", {"inboxID": inbox_id}))
        return out

    def _apply_job(self, job: dict) -> list[Transition]:
        if job.get("sessionID") not in self.sessions or not job.get("id"):
            return []
        out: list[Transition] = []
        child = job.get("childSessionID")
        if child:
            self.sessions.add(child)
        if job.get("status") == "running":
            if job["id"] not in self.jobs:
                out.append(("job.started", job))
            self.jobs[job["id"]] = job
        elif self.jobs.pop(job["id"], None) is not None:
            out.append(("job.ended", job))
        return out

    def reset(self, *, active: bool, jobs: list[dict], inbox: list[dict]) -> None:
        """Rebuild from the server's view (after missed events)."""
        self.running = active
        grew = True
        while grew:
            grew = False
            for job in jobs:
                child = job.get("childSessionID")
                if job.get("sessionID") in self.sessions and child and child not in self.sessions:
                    self.sessions.add(child)
                    grew = True
        self.jobs = {j["id"]: j for j in jobs
                     if j.get("status") == "running" and j.get("sessionID") in self.sessions}
        inbox_ids = {i["id"] for i in inbox if i.get("id")}
        self.quiet &= inbox_ids
        self.pending = inbox_ids - self.quiet
