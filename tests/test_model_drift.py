"""Model-drift pin tests (2026-12-21): header showed qwen3.8:27b loaded
while the goal worker was Glimmer. Causes: introspection reassigned the
worker after 4 no-progress rounds, switch-when-stuck could hand a round to
Qwen, and chat warm-up could evict the goal worker. Extracts functions by
AST (app.py/goals.py import PC-only modules)."""
import ast, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def extract(fname, want, ns):
    tree = ast.parse((ROOT / fname).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            exec(compile(ast.Module([node], []), fname, "exec"), ns)
    assert want <= set(ns), (fname, want - set(ns))
    return ns

n = 0
def check(cond, msg):
    global n; n += 1; assert cond, msg

# goals.model_switch_allowed: opt-in only
g = extract("goals.py", {"model_switch_allowed"}, {"os": os})
os.environ.pop("BRIDGE_GOAL_MODEL_SWITCH", None)
check(g["model_switch_allowed"]({"model": "muse-glimmer-1.5:latest"}) is False, "pinned by default")
check(g["model_switch_allowed"]({}) is False, "empty goal pinned")
check(g["model_switch_allowed"](None) is False, "None pinned")
check(g["model_switch_allowed"]({"allow_model_switch": True}) is True, "goal opt-in")
os.environ["BRIDGE_GOAL_MODEL_SWITCH"] = "1"
check(g["model_switch_allowed"]({}) is True, "env opt-in")
os.environ.pop("BRIDGE_GOAL_MODEL_SWITCH", None)

# app.warm_blocked_by_goal / active_goal_workers with a fake goals module
class FakeGoals:
    ACTIVE_STATES = ("planning", "running", "waiting_job")
    rows = []
    @staticmethod
    def listing():
        return FakeGoals.rows

a = extract("app.py", {"_weights", "active_goal_workers", "warm_blocked_by_goal"},
            {"goals": FakeGoals})
FakeGoals.rows = [{"id": "g1", "status": "running", "round": 30,
                   "model": "muse-glimmer-1.5:latest"},
                  {"id": "g2", "status": "done", "round": 3, "model": "qwen3.8:27b"}]
check([x["id"] for x in a["active_goal_workers"]()] == ["g1"], "active only")
check(a["warm_blocked_by_goal"]("qwen3.8:27b")["id"] == "g1", "qwen warm blocked")
check(a["warm_blocked_by_goal"]("muse-glimmer-1.5") is None, "glimmer warm allowed")
check(a["warm_blocked_by_goal"]("muse-glimmer-1.5:latest") is None, "tag variant allowed")
FakeGoals.rows = [{"id": "g3", "status": "waiting_job", "round": 31,
                   "model": "muse-glimmer-1.5:latest"}]
check(a["warm_blocked_by_goal"]("qwen3-coder:30b") is not None, "waiting_job still owns GPU plan")
FakeGoals.rows = []
check(a["warm_blocked_by_goal"]("qwen3.8:27b") is None, "no goal, no block")

# wiring present in source
gsrc = (ROOT / "goals.py").read_text(encoding="utf-8")
check('"switch": model_switch_allowed(g)' in gsrc, "goal opts pin switch")
check("keeping {g['model']} as worker" in gsrc, "introspection keeps worker")
asrc = (ROOT / "app.py").read_text(encoding="utf-8")
check("blocker = warm_blocked_by_goal(m)" in asrc, "warm endpoint guard")
check('"active_goals"' in asrc, "status exposes goal worker")
isrc = (ROOT / "index.html").read_text(encoding="utf-8")
check("goal worker: " in isrc, "header labels goal worker")

print(f"{n}/{n} model-drift tests passed")
