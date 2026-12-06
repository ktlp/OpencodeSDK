"""A live console for the interactive examples: watch an agent work and steer it as you type.

    ┌──────────────────────────────────────────────────────────────────────────┐
    │ [  12.3s] → trader   WINDOW 2 OPEN. Next delivery hour: demand ...       │  everything the agent
    │ [  14.0s]   trader   thinking: Forecast 115, shortfall costs 2x ...      │  receives, thinks, says
    │ [  15.2s]   trader   Shortfalls cost more than surplus, so ...           │  and does (scrolls)
    │ [  15.2s]   trader   tool read {"path": "notes.md"}                      │
    ├──────────────────────────────────────────────────────────────────────────┤
    │  0:15 │ trader: thinking (412 chars) "...the heatwave" │ window 2: 9s left │  status bar (live)
    │ steer> expect a heatwave from now on_                                    │  your line
    └──────────────────────────────────────────────────────────────────────────┘

What you type:
    text      goes to the agent at once: `inject("USER: text", wake=True)`. It lands after the
              running tool, before the model's next step; an idle agent starts a run on it.
    !text     the same, but cuts the running tool short: `inject(..., interrupt=True)`
    /stop     stop the agent: `session.interrupt()` (it keeps its history)
    /tui      how to open OpenCode's own TUI on this session, to watch (and type) there too
    /quit     end the example now (Ctrl-D too; Ctrl-C aborts)

Standard library only: an ANSI scroll region and cbreak-mode input. Without a terminal
(piped, CI) it only prints the activity, and nothing is read.
"""
from __future__ import annotations

import asyncio
import codecs
import io
import json
import os
import re
import shutil
import signal
import sys
from typing import Awaitable, Callable

from _common import elapsed

from opencode_client import Session

LineHandler = Callable[[str, bool], Awaitable[None]]  # (text, interrupt) -> None

DIM, BOLD, RESET = "\x1b[2m", "\x1b[1m", "\x1b[0m"
CYAN, YELLOW, RED, MAGENTA, GREEN = "\x1b[36m", "\x1b[33m", "\x1b[31m", "\x1b[35m", "\x1b[32m"
HELP = ("type a line to steer the agent · !line cuts its running tool short · /stop interrupts it · "
        "/tui opens OpenCode's TUI on it · /quit ends")


def _one_line(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class _Lines(io.TextIOBase):
    """sys.stdout/stderr stand-in while the console runs: whole lines go to the scroll region."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit, self._partial = emit, ""

    def write(self, s: str) -> int:
        *lines, self._partial = (self._partial + s).split("\n")
        for line in lines:
            self._emit(line)
        return len(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


class Console:
    """Shows a session tree live (the root and its subagents) and turns your lines into steering.

        async with Console(session, status=lambda: "window 2: 9s left") as console:
            ...  # the example; print() and say() lines appear above the status bar

    on_line(text, interrupt) replaces what a typed line does (default: inject it as `USER: ...`).
    `/quit` ends the `async with` body early: the code after it (summaries) still runs.
    """

    def __init__(self, session: Session, *, name: str = "agent", on_line: LineHandler | None = None,
                 status: Callable[[], str] | None = None, thinking_chars: int = 600) -> None:
        """name: what to call the session's own agent (subagents are named after their agent)."""
        self.session = session
        self.on_line = on_line or self._inject
        self.status = status or (lambda: "")
        self.thinking_chars = thinking_chars  # a thinking block is cut to this many characters (the log has it all)
        self.interactive = os.name == "posix" and sys.stdin.isatty() and sys.stdout.isatty()
        self.sent: list[str] = []  # every line you sent to the agent
        self._out = sys.stdout
        self._names: dict[str, str] = {session.id: name}  # session id -> agent name
        self._doing: dict[str, str] = {}  # session id -> what it is doing now
        self._stream: dict[str, str] = {}  # session id -> the thinking/text being streamed
        self._tools: dict[str, str] = {}  # tool call id -> tool name
        self._buf = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._rows, self._cols = 24, 80
        self._unsubscribe: Callable[[], None] | None = None
        self._tasks: set[asyncio.Task] = set()
        self._ticker: asyncio.Task | None = None
        self._termios = None
        self._body: asyncio.Task | None = None
        self._quitting = False
        self._cut_at = -60.0  # when you last sent `!line` (its interrupt resumes the run)

    # ---- lifecycle -----------------------------------------------------
    async def __aenter__(self) -> "Console":
        self._body = asyncio.current_task()
        self._unsubscribe = self.session.server.bus.subscribe("**", self._on_event)
        if self.interactive:
            self._start_screen()
        self.print(f"{DIM}{HELP}{RESET}")
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        if self._unsubscribe:
            self._unsubscribe()
        for task in list(self._tasks):
            task.cancel()
        if self.interactive:
            self._stop_screen()
        if exc_type is asyncio.CancelledError and self._quitting and self._body is not None:
            self._body.uncancel()  # our own /quit: the code after the `async with` runs normally
            return True
        return False

    def _start_screen(self) -> None:
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._termios = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # keys arrive one by one, unechoed; Ctrl-C still raises KeyboardInterrupt
        self._out = sys.stdout
        sys.stdout = sys.stderr = _Lines(self.print)
        loop = asyncio.get_running_loop()
        loop.add_reader(fd, self._on_keys)
        loop.add_signal_handler(signal.SIGWINCH, self._layout)
        self._write("\n\n")  # make room for the two bottom lines without hiding what is on screen
        self._layout()
        self._ticker = self._spawn(self._tick())

    def _stop_screen(self) -> None:
        import termios

        loop = asyncio.get_running_loop()
        loop.remove_reader(sys.stdin.fileno())
        loop.remove_signal_handler(signal.SIGWINCH)
        sys.stdout, sys.stderr = self._out, sys.__stderr__
        # drop the scroll region, clear the status and input lines, leave the cursor below the output
        self._write(f"\x1b[r\x1b[{self._rows - 1};1H\x1b[J")
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._termios)
        self._termios = None  # print() writes plain lines from now on

    # ---- screen --------------------------------------------------------
    def _write(self, s: str) -> None:
        self._out.write(s)
        self._out.flush()

    def _layout(self) -> None:
        size = shutil.get_terminal_size()
        self._rows, self._cols = max(size.lines, 5), max(size.columns, 20)
        self._write(f"\x1b[1;{self._rows - 2}r")  # output scrolls in rows 1..rows-2
        self._draw_bottom()

    def _draw_bottom(self) -> None:
        if not self.interactive or self._termios is None:
            return
        try:
            status = self.status()
        except Exception as e:  # a broken status callback must not break the screen
            status = f"status error: {e!r}"
        bar = _one_line(" │ ".join(p for p in (self._clock(), self._activity(), status) if p), self._cols - 2)
        prompt = "steer> "
        room = self._cols - len(prompt) - 1
        line = self._buf if len(self._buf) <= room else "…" + self._buf[-(room - 1):]
        self._write(f"\x1b[{self._rows - 1};1H\x1b[2K\x1b[7m {bar.ljust(self._cols - 2)}\x1b[0m"
                    f"\x1b[{self._rows};1H\x1b[2K{BOLD}{prompt}{RESET}{line}")

    def print(self, text: str) -> None:
        """A line above the status bar (or plain stdout without a terminal)."""
        if not self.interactive or self._termios is None:
            if not self._out.isatty():
                text = re.sub(r"\x1b\[[0-9;]*m", "", text)  # no colors in a file or pipe
            print(text, file=self._out, flush=True)
            return
        self._write(f"\x1b[{self._rows - 2};1H\n\r{text}{RESET}")
        self._draw_bottom()

    def _say(self, who: str, text: str, color: str = "") -> None:
        self.print(f"{DIM}[{elapsed():6.1f}s]{RESET} {color}{who:<10.10} {text}")

    def _clock(self) -> str:
        s = int(elapsed())
        return f"{s // 60}:{s % 60:02d}"

    def _activity(self) -> str:
        busy = [f"{self._names.get(sid, 'agent')}: {doing}" for sid, doing in self._doing.items() if doing]
        return " · ".join(busy) if busy else ("idle" if self.session.idle else "working")

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            self._draw_bottom()

    # ---- keyboard ------------------------------------------------------
    def _on_keys(self) -> None:
        try:
            text = self._decoder.decode(os.read(sys.stdin.fileno(), 1024))
        except OSError:
            return
        for ch in text:
            if ch == "\x1b":  # arrow keys and other escape sequences: ignored
                break
            if ch in "\r\n":
                line, self._buf = self._buf.strip(), ""
                if line:
                    self._spawn(self._handle(line))
            elif ch in "\x7f\x08":
                self._buf = self._buf[:-1]
            elif ch == "\x15":  # Ctrl-U
                self._buf = ""
            elif ch == "\x17":  # Ctrl-W
                kept = self._buf.rstrip()
                self._buf = kept[: kept.rfind(" ") + 1]
            elif ch == "\x04" and not self._buf:  # Ctrl-D
                self._spawn(self._handle("/quit"))
            elif ch.isprintable():
                self._buf += ch
        self._draw_bottom()

    async def _handle(self, line: str) -> None:
        try:
            if line in ("/quit", "/exit"):
                self._say("you", "/quit: ending the example", YELLOW)
                self._quitting = True
                if self._body is not None:
                    self._body.cancel()
            elif line == "/stop":
                self._say("you", "/stop", YELLOW)
                stopped = await self.session.interrupt()
                self._say("console", "interrupted the agent" if stopped else "nothing was running", YELLOW)
            elif line == "/tui":
                self._say("console", "watch (and type) in OpenCode's TUI, in another terminal:", YELLOW)
                self.print(f"    {self._tui_command()}")
            elif line in ("/help", "/?"):
                self.print(f"{DIM}{HELP}{RESET}")
            elif line.startswith("/"):
                self._say("console", f"unknown command {line.split()[0]}; {HELP}", RED)
            elif line.startswith("!") and line[1:].strip():
                self._say("you", f"{line[1:].strip()}  (cutting the running tool short)", YELLOW + BOLD)
                self.sent.append(line[1:].strip())
                self._cut_at = elapsed()
                await self.on_line(line[1:].strip(), True)
            else:
                self._say("you", line, YELLOW + BOLD)
                self.sent.append(line)
                await self.on_line(line, False)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # keep the console alive whatever a command does
            self._say("console", f"{type(e).__name__}: {e}", RED)

    async def _inject(self, text: str, interrupt: bool) -> None:
        await self.session.inject(f"USER: {text}", wake=True, interrupt=interrupt)

    def _tui_command(self) -> str:
        server = self.session.server
        auth = f"OPENCODE_SERVER_PASSWORD='{server.password}' " if server.password else ""
        return f"{auth}opencode --server {server.url} --session {self.session.id}"

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ---- the agent's activity ---------------------------------------------
    def _on_event(self, event: dict) -> None:
        if not self.session.state.involves(event):
            return
        etype = event.get("type") or ""
        data = event.get("data") or {}
        sid = data.get("sessionID")
        if etype == "experimental.job.updated":
            info = data.get("info") or {}
            if info.get("childSessionID") and info.get("agent"):
                self._names.setdefault(info["childSessionID"], info["agent"])
            return
        if not sid:
            return
        who = self._names.get(sid, "agent")
        if etype == "session.step.started":
            if sid != self.session.id:
                self._names[sid] = who = data.get("agent") or who
            model = data.get("model") or {}
            self._doing[sid] = f"waiting for {model.get('id', 'the model')}"
        elif etype == "session.inbox.enqueued":
            item = data.get("item") or {}
            text = str((item.get("payload") or {}).get("text") or "")
            if item.get("type") == "user" and text:
                self._say(f"→ {who}", _one_line(text, 400), MAGENTA)
            elif text.lstrip().startswith("<background-result"):
                self._say(f"→ {who}", "a subagent reported back", MAGENTA)
        elif etype in ("session.reasoning.started", "session.text.started"):
            self._stream[sid] = ""
        elif etype in ("session.reasoning.delta", "session.text.delta"):
            self._stream[sid] = self._stream.get(sid, "") + str(data.get("delta") or "")
            kind = "thinking" if "reasoning" in etype else "writing"
            tail = _one_line(self._stream[sid], 10_000)[-50:]
            self._doing[sid] = f"{kind} ({len(self._stream[sid])} chars) “…{tail}”"
        elif etype == "session.reasoning.ended":
            text = data.get("text") or self._stream.get(sid, "")
            if text.strip():
                self._say(who, f"{DIM}thinking: {_one_line(text, self.thinking_chars)}", "")
        elif etype == "session.text.ended":
            text = (data.get("text") or self._stream.get(sid, "")).strip()
            for i, line in enumerate(l for l in text.splitlines() if l.strip()):
                self._say(who if i == 0 else "", f"{BOLD}{line}", GREEN)
        elif etype == "session.tool.input.started":
            self._tools[data.get("id")] = data.get("name") or "?"
            self._doing[sid] = f"calling {self._tools[data.get('id')]}"
        elif etype == "session.tool.called":
            name = self._tools.get(data.get("id"), data.get("name") or "?")
            self._doing[sid] = f"running {name}"
            self._say(who, f"tool {name} {_one_line(json.dumps(data.get('input'), ensure_ascii=False), 160)}", CYAN)
        elif etype == "session.tool.failed":
            error = data.get("error") or {}
            self._say(who, f"tool {self._tools.get(data.get('id'), '?')} failed: "
                           f"{_one_line(error.get('message') or error.get('type'), 200)}", RED)
        elif etype == "session.step.failed":
            error = data.get("error") or {}
            if error.get("type") != "aborted":
                self._say(who, f"model call failed: {_one_line(error.get('message') or error.get('type'), 200)}", RED)
        elif etype == "session.execution.interrupted":
            self._doing[sid] = ""
            if sid == self.session.id and elapsed() - self._cut_at < 10:
                self._say(who, "running tool cut short: it goes on with your line", YELLOW)
            else:
                self._say(who, "interrupted", RED)
        elif etype == "session.execution.failed":
            self._doing[sid] = ""
            error = data.get("error") or {}
            self._say(who, f"run failed: {_one_line(error.get('message') or error.get('type'), 200)}", RED)
        elif etype == "session.execution.succeeded":
            self._doing[sid] = ""
        self._draw_bottom()
