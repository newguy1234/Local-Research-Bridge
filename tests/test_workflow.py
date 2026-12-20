"""The LangGraph goal workflow: route picks plan/round/wait, gate and notify run after a step, the trace is kept."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import workflow

workflow.DB = Path(tempfile.mkdtemp()) / "wf.sqlite3"
workflow.notify = lambda title, text: SENT.append(text)
SENT = []


class FakeGoals:
    ACTIVE_STATES = ("planning", "running", "waiting_job")
    import threading
    _lock = threading.Lock()
    G = {"id": "g1", "goal": "demo goal", "status": "queued", "checks": [], "round": 0}

    @classmethod
    def load(cls, gid):
        return dict(cls.G)

    @classmethod
    def save(cls, g):
        cls.G = dict(g)

    @staticmethod
    def budget_exceeded(g):
        return ""


class FakeRunner:
    calls = []

    def plan(self, g):
        self.calls.append("plan")
        FakeGoals.G.update(status="awaiting_approval")

    def round(self, g):
        self.calls.append("round")
        FakeGoals.G.update(round=g["round"] + 1)

    def wait(self, g):
        self.calls.append("wait")


def test_workflow_steps_and_trace():
    assert workflow.AVAILABLE
    r = FakeRunner()
    workflow.step(r, FakeGoals, "g1")                      # no checks yet -> plan -> notify (needs approval)
    assert r.calls == ["plan"] and SENT and "approval" in SENT[-1]
    FakeGoals.G.update(status="running", checks=[{"id": "C1"}])
    out = workflow.step(r, FakeGoals, "g1")                # checks -> round -> gate -> notify
    assert r.calls == ["plan", "round"] and out["phase"] == "round" and out["status_after"] == "running"
    FakeGoals.G.update(waiting={"job": "j1"})
    workflow.step(r, FakeGoals, "g1")
    assert r.calls[-1] == "wait"
    FakeGoals.G.update(status="paused")
    workflow.step(r, FakeGoals, "g1")                      # not active: route ends, nothing runs
    assert r.calls == ["plan", "round", "wait"]
    tr = workflow.trace("g1")
    nodes = [x["node"] for x in tr]
    assert "round" in nodes and "plan" in nodes and "gate" in nodes, nodes


if __name__ == "__main__":
    test_workflow_steps_and_trace(); print("all passed")
