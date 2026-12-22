"""Suggestion triage 2026-12-21: decided friction counters must not resurface with a new
count/round, and finished background job log tails surface in the stored report (critic r25)."""
import importlib.util
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # i050: goals imports guard etc.

# goals.py imports app-side helpers; stub the minimum so the pure helpers can load.
for name in ("app", "goal_tasks", "knowledge", "papers"):
    sys.modules.setdefault(name, types.ModuleType(name))

spec = importlib.util.spec_from_file_location(
    "goals_triage", pathlib.Path(__file__).resolve().parent.parent / "goals.py" if (pathlib.Path(__file__).resolve().parent.parent / "goals.py").exists() else pathlib.Path(__file__).with_name("goals.py"))
try:
    goals = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(goals)
except Exception:
    # Fall back to exec-ing only the helper definitions if module import needs the full app.
    _gp = pathlib.Path(__file__).resolve().parent.parent / "goals.py"
    src = (_gp if _gp.exists() else pathlib.Path(__file__).with_name("goals.py")).read_text(encoding="utf-8")  # i050: was Path.index
    start = src.index("def suggestion_key")
    end = src.index("def efficiency")
    goals = types.SimpleNamespace()
    exec("import re\n" + src[start:end], goals.__dict__)

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print("PASS", name)
    else:
        failed += 1
        print("FAIL", name)


log = [
    {"text": "error: 26 times so far (since round 21)", "decision": "accepted"},
    {"text": "wrong path: 22 times so far (since round 21)", "decision": "accepted"},
    {"text": "critic r2: Surface background-job status", "decision": "accepted"},
]
pending = [
    "error: 27 times so far (since round 25)",
    "wrong path: 22 times so far (since round 25)",
    "repeated call: 6 times so far (since round 25)",
    "critic r25: Surface the tail of finished background job logs",
]
kept = goals.filter_decided_suggestions(pending, log)
check("decided error counter filtered despite new count", pending[0] not in kept)
check("decided wrong-path counter filtered despite new round", pending[1] not in kept)
check("undecided repeated-call kept", pending[2] in kept)
check("undecided critic suggestion kept", pending[3] in kept)
check("friction key stable", goals.suggestion_key(pending[0]) == "friction:error")
check("critic key is prefix", goals.suggestion_key(pending[3]) == pending[3][:60])

ev = [
    {"type": "tool_result", "name": "job tfidf log", "text": "fold 0\n5-fold CV 0.4673\n[job finished, exit code 0]"},
    {"type": "tool_result", "name": "read_file", "text": "not a job"},
    {"type": "tool_call", "name": "job x log", "text": "ignored"},
]
tails = goals.finished_job_tails(ev)
check("finished job tail surfaced", "5-fold CV 0.4673" in tails and "exit code 0" in tails)
check("non-job results excluded", "not a job" not in tails)
check("empty events safe", goals.finished_job_tails([]) == "")

print(f"{passed}/{passed + failed} passed")
sys.exit(1 if failed else 0)
