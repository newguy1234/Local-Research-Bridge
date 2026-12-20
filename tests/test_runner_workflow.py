"""The real Runner.run drives a goal through the LangGraph workflow, with checkpoints, usage and the trace."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goals
import workflow

tmp = Path(tempfile.mkdtemp())
goals.GOALS = tmp
goals.RUNNER_LOCK = tmp / "runner.lock"
workflow.DB = tmp / "wf.sqlite3"
workflow.notify = lambda *a: None


class App:
    USAGE = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0}
    ACTIVE = {"n": 0}

    def unload_all(self):
        pass


def test_run_plans_then_stops_for_approval():
    r = goals.Runner.__new__(goals.Runner)
    r.app, r.current = App(), None
    g = {"id": "t1", "goal": "write a report", "project": "p", "model": "m", "critic_model": "m", "status": "queued", "round": 0,
         "checks": [], "protect": [], "protected": {}, "plan": [], "next": "", "objections": [], "notes": [], "inbox": [], "jobs": {},
         "waiting": None, "no_progress": 0, "tried_models": ["m"], "why": "", "replan_note": ""}
    goals.save(g)

    def fake_plan(g, comment=""):
        App.USAGE["calls"] += 3
        with goals._lock:
            x = goals.load(g["id"])
            x["status"] = "awaiting_approval"
            goals.save(x)
    r.plan = fake_plan
    goals.gpu_ready = lambda app, model: True
    goals.own_runner = lambda: True
    r.run("t1")
    x = goals.load("t1")
    assert x["status"] == "awaiting_approval"
    assert x["usage"]["llm_calls"] == 3                        # resource accounting around the step
    assert not (tmp / "t1" / "checkpoint.json").exists()       # the crash checkpoint was cleared
    assert [s["node"] for s in workflow.trace("t1")][:3] == ["notify", "plan", "route"]


def test_crash_loop_blocks():
    import goal_recovery, json, os
    g = goals.load("t1")
    g["status"] = "running"
    goals.save(g)
    r = goals.Runner.__new__(goals.Runner)
    r.app, r.current = App(), None
    for i in range(3):  # three crashes in the same round
        (tmp / "t1" / "checkpoint.json").write_text(json.dumps({"round": 0, "phase": "round", "pid": 999999}))
        def boom(g):
            raise SystemExit  # never reached: the crash is detected first on the third time
        r.round = boom
        try:
            r.run("t1")
        except SystemExit:
            pass
    assert goals.load("t1")["status"] == "blocked"


if __name__ == "__main__":
    test_run_plans_then_stops_for_approval(); test_crash_loop_blocks(); print("all passed")
