"""Goal runs as a LangGraph workflow. One invocation = one step of a goal:

    START -> route -> plan ----------------------> notify -> END
                   -> round -> gate -> notify -> END
                   -> wait  -> gate -> notify -> END
                   -> (nothing to do) ----------> END

route   reads the goal and picks the step (no checks yet = plan; a background job = wait; else a worker round).
plan / round / wait call the existing Runner methods (the app's planner, worker, checks, critic and judge).
gate    after a step: budgets and the deadline; the critic's goal-change proposal waits for the user.
notify  n8n-style side effect: a desktop notification when the goal needs the user or ends.

Every node transition is checkpointed in SQLite (thread = goal id), so the app can show the trace of what ran, and
the Runner's outer loop keeps its pause/stop, GPU and turn-taking logic. Without langgraph installed the Runner uses
its own loop (same steps), so this is an engine, not a requirement."""
import json
import os
import sqlite3
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import TypedDict

try:
    from langgraph.graph import END, START, StateGraph
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        SqliteSaver = None
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

import platform_util as plat

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "goals" / "workflow.sqlite3"
NOTIFY_ON = {"awaiting_approval": "needs your approval", "blocked": "is blocked", "won": "reached its goal",
             "done": "is done", "out_of_time": "ran out of time", "out_of_budget": "ran out of budget"}


class Step(TypedDict, total=False):
    gid: str
    phase: str
    status_before: str
    status_after: str
    round: int
    note: str
    t: str


def notify(title, text):
    """A desktop notification (macOS: Notification Center). Best effort, never raises."""
    try:
        if plat.IS_MAC:
            s = lambda x: str(x).replace("\\", "\\\\").replace('"', '\\"')[:200]
            subprocess.Popen(["osascript", "-e", f'display notification "{s(text)}" with title "{s(title)}"'])
        elif plat.IS_WIN:  # a tray balloon via PowerShell (no extra packages), hidden console
            s = lambda x: str(x).replace("'", "''")[:200]
            ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
                  "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
                  f"$n.ShowBalloonTip(8000, '{s(title)}', '{s(text)}', 'Info'); Start-Sleep 9; $n.Dispose()")
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], creationflags=plat.CREATE_NO_WINDOW)
        elif plat.shutil.which("notify-send"):
            subprocess.Popen(["notify-send", title, text])
    except Exception:
        pass


def build(runner, goals_mod):
    """The compiled graph for one Runner (nodes close over it)."""

    def route(s: Step):
        g = goals_mod.load(s["gid"])
        phase = "plan" if not g["checks"] else "wait" if g.get("waiting") else "round"
        if g["status"] not in goals_mod.ACTIVE_STATES + ("queued",):
            phase = "none"
        return {"phase": phase, "status_before": g["status"], "round": g.get("round", 0), "t": datetime.now().isoformat(timespec="seconds")}

    def plan(s: Step):
        runner.plan(goals_mod.load(s["gid"]))
        return {"note": "proposal written"}

    def round_(s: Step):
        runner.round(goals_mod.load(s["gid"]))
        return {"note": "round finished"}

    def wait(s: Step):
        runner.wait(goals_mod.load(s["gid"]))
        return {"note": "job checked"}

    def gate(s: Step):
        g = goals_mod.load(s["gid"])
        notes = []
        over = goals_mod.budget_exceeded(g)
        if over:
            notes.append(over)
        if g.get("pending_change"):
            notes.append("the critic proposes a goal change: waiting for your decision (the run continues on the current goal)")
        return {"note": "; ".join(notes) or s.get("note", "")}

    def notify_node(s: Step):
        g = goals_mod.load(s["gid"])
        st = g["status"]
        if st != s.get("status_before") and st in NOTIFY_ON:
            notify("Local Research Bridge", f"Goal {NOTIFY_ON[st]}: {g['goal'][:120]}")
        elif g.get("pending_change") and not g["pending_change"].get("notified"):
            notify("Local Research Bridge", "The critic proposes a change to a goal: open Goals to accept or reject it")
            with goals_mod._lock:
                gg = goals_mod.load(s["gid"])
                if gg.get("pending_change"):
                    gg["pending_change"]["notified"] = True
                    goals_mod.save(gg)
        return {"status_after": st}

    def traced(name, fn):
        def run(s: Step):
            out = fn(s)
            record(s["gid"], name, {**s, **(out or {})})
            return out
        return run

    sg = StateGraph(Step)
    for name, fn in (("route", route), ("plan", plan), ("round", round_), ("wait", wait), ("gate", gate), ("notify", notify_node)):
        sg.add_node(name, traced(name, fn))
    sg.add_edge(START, "route")
    sg.add_conditional_edges("route", lambda s: s["phase"], {"plan": "plan", "round": "round", "wait": "wait", "none": END})
    sg.add_edge("plan", "notify")
    sg.add_edge("round", "gate")
    sg.add_edge("wait", "gate")
    sg.add_edge("gate", "notify")
    sg.add_edge("notify", END)
    saver = None
    if SqliteSaver is not None:
        DB.parent.mkdir(parents=True, exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(str(DB), check_same_thread=False))
    return sg.compile(checkpointer=saver) if saver else sg.compile()


_graphs = {}
_lock = threading.Lock()


def step(runner, goals_mod, gid):
    """Run one step of goal gid through the graph. Exceptions propagate to the Runner's recovery logic."""
    with _lock:
        graph = _graphs.get(id(runner))
        if graph is None:
            graph = _graphs[id(runner)] = build(runner, goals_mod)
    cfg = {"configurable": {"thread_id": gid}, "recursion_limit": 20}
    return graph.invoke({"gid": gid}, cfg)


def _tcon():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB), check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS trace (gid TEXT, t TEXT, node TEXT, phase TEXT, round INTEGER, status TEXT, note TEXT)")
    return con


def record(gid, node, s):
    try:
        with _tcon() as con:
            con.execute("INSERT INTO trace VALUES (?,?,?,?,?,?,?)", (gid, datetime.now().isoformat(timespec="seconds"), node, s.get("phase", ""),
                                                                    s.get("round"), s.get("status_after") or s.get("status_before") or "", str(s.get("note") or "")[:300]))
            con.execute("DELETE FROM trace WHERE gid = ? AND rowid NOT IN (SELECT rowid FROM trace WHERE gid = ? ORDER BY rowid DESC LIMIT 2000)", (gid, gid))
    except sqlite3.Error:
        pass


def trace(gid, limit=60):
    """The recent node transitions of a goal, newest first: [{t, node, phase, round, status, note}]."""
    if not DB.exists():
        return []
    try:
        with _tcon() as con:
            rows = con.execute("SELECT t, node, phase, round, status, note FROM trace WHERE gid = ? ORDER BY rowid DESC LIMIT ?", (gid, limit)).fetchall()
    except sqlite3.Error:
        return []
    return [dict(zip(("t", "node", "phase", "round", "status", "note"), r)) for r in rows]
