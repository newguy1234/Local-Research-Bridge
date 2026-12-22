"""i030 GPU training handoff tests (mock Ollama/job; no GPU, no PC). Run: python3 test_gpu_handoff.py"""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # i050: repo root, not a VM-only copy
sys.path.insert(0, str(Path(__file__).parent))
import goals

fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

# command safety
check("destructive refused", "destructive" in goals.training_command_error("Remove-Item -Recurse out"))
check("--final refused", "--final" in goals.training_command_error("python src/goal_system.py --final"))
check("kaggle submit refused", "submission" in goals.training_command_error("kaggle competitions submit -f sub.csv"))
check("normal training ok", goals.training_command_error('python src/train_reader.py --epochs 1') == "")
check("empty refused", goals.training_command_error("") != "")

# interpreter extraction incl. quoted path with spaces (critic r16/r22)
cmd = r'& "C:\Users\test\Documents\GitHub\My Project 2027\.venv-train\Scripts\python.exe" checks/smoke.py'
check("quoted exe with spaces", goals.python_exe_from_command(cmd).endswith(r".venv-train\Scripts\python.exe"))
_proj = os.path.join(os.path.abspath(os.sep), "proj")  # native root: /proj or C:\\proj
_joined = goals.python_exe_from_command(r".venv\Scripts\python.exe x.py", _proj)
check("relative exe joins project", _joined.replace("/", os.sep).startswith(_proj)
      and _joined.replace("\\", "/").endswith(".venv/Scripts/python.exe"))
_joined_fwd = goals.python_exe_from_command(".venv/Scripts/python.exe x.py", _proj)
check("relative exe (forward slashes) joins project",
      _joined_fwd.replace("/", os.sep).startswith(_proj)
      and _joined_fwd.replace("\\", "/").endswith(".venv/Scripts/python.exe"))

# preflight fail-fast before unload (critic r20/r22)
ok, msg = goals.preflight_training(cmd, "", ["numpy"])
check("missing interpreter refused", not ok and "not found" in msg)
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / "python.exe"; exe.write_text("x")
    c2 = f'"{exe}" train.py'
    ok, msg = goals.preflight_training(c2, "", ["numpy"], runner=lambda e, c: (1, "ModuleNotFoundError: No module named 'numpy'"))
    check("import failure refused with tail", not ok and "numpy" in msg)
    ok, msg = goals.preflight_training(c2, "", ["numpy"], runner=lambda e, c: (0, "PREFLIGHT OK"))
    check("import ok passes", ok and "preflight OK" in msg)
ok, _ = goals.preflight_training("python train.py", "", ["numpy"])
check("no explicit exe relies on env", ok)

# empty round (critic r23)
check("empty round named", "0 tool calls" in goals.empty_report_error("plan", 0, []))
check("real round ok", goals.empty_report_error("did", 3, []) == "")

# tool registered
check("tool in TOOLS", "request_gpu_training" in goals.TOOL_NAMES)

# atomic flow with mocks: preflight -> checkpoint -> unload -> start -> Halt(wait_job), state persisted
with tempfile.TemporaryDirectory() as d:
    goals.GOALS = Path(d) / "goals"; goals.GOALS.mkdir(parents=True)
    proj = Path(d) / "proj"; proj.mkdir()
    exe = proj / "python.exe"; exe.write_text("x")
    goals.guard.project_folder = lambda name: str(proj)
    goals.guard.command_ok = lambda c: (True, "")
    goals.live_jobs = lambda gid: []
    g = {"id": "t1", "goal": "x", "project": "p", "model": "muse-glimmer-1.5:latest",
         "overseer_model": "qwen3:1.7b", "round": 25, "jobs": {}, "checks": []}
    (goals.GOALS / "t1").mkdir(); goals.save(g)
    order = []
    class FakeApp:
        def unload_all(self): order.append("unload")
        def free_gpu_mb(self): return 22000
    goals.APP = FakeApp()
    orig_start = goals.run_tool
    def fake_run_tool(name, a, opts, needs_ok=None):
        if name == "start_job":
            order.append("start")
            gg = goals.load("t1")
            assert gg["gpu_handoff"]["state"] == "paused_for_training", gg["gpu_handoff"]
            assert gg["gpu_handoff"]["vram_free_mb_after_unload"] == 22000
            return "Job gpu_train started (pid 123); log: x.log. Call wait_job"
        return orig_start(name, a, opts, needs_ok)
    goals.run_tool = fake_run_tool
    try:
        orig_start("request_gpu_training",
                       {"command": f'"{exe}" train_reader.py', "reason": "8B reader; keep if blend>=0.618",
                        "expected_vram_mb": 18000, "imports": []}, {"_goal": "t1"})
        check("handoff raises Halt", False)
    except goals.Halt as h:
        check("handoff raises Halt(wait_job)", h.why == "wait_job")
    check("unload before start", order == ["unload", "start"])
    gg = goals.load("t1")
    check("state training persisted", gg["gpu_handoff"]["state"] == "training" and gg["gpu_handoff"]["job"] == "gpu_train")
    check("waiting persisted (restart recovery)", gg["waiting"]["job"] == "gpu_train" and gg["waiting"]["handoff"])
    check("worker/overseer recorded", gg["gpu_handoff"]["worker_model"].startswith("muse-glimmer")
          and gg["gpu_handoff"]["overseer_model"] == "qwen3:1.7b")
    # refusal paths do not unload
    order.clear()
    out = orig_start("request_gpu_training", {"command": "git push", "reason": "x"}, {"_goal": "t1"})
    check("destructive via tool refused, no unload", out.startswith("Refused") and order == [])

print(f"\n{ 'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
sys.exit(1 if fails else 0)
