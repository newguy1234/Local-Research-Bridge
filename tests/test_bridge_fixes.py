"""Regression tests for the 2026-12-18 fixes (supervisor-written; uses a fake Ollama, no GPU needed):
1. broken tool-call JSON from Ollama is recovered from, not shown as a fatal error;
2. a model stuck repeating one call hands the task to another installed model (different weights);
3. a running background task stops when asked, recorded as 'stopped';
4. paper_reader without a path explains what it needs."""
import json
import os
import sys
import tempfile
os.environ["BRIDGE_NO_WAKE"] = "1"  # i049: never touch the real Windows wake task
_TMP = tempfile.mkdtemp()
os.environ["BRIDGE_TASKS_FILE"] = _TMP + "/tasks.json"
os.environ["BRIDGE_TASK_RESULTS"] = _TMP + "/results"
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = ["app.py"]
import app  # noqa: E402
import tasks  # noqa: E402


class Fake:
    def __init__(self, lines):
        self.lines = [json.dumps(x).encode() + b"\n" for x in lines]

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


def setup(fake_open, gpu_mb=24000):
    app.ollama_open = fake_open
    # the machine is fake too: a switch is refused when the new model does not fit (vram_admission), so without this the
    # result depended on the real card (0 MB free on CI, or whatever a running job leaves free on a PC)
    app.free_gpu_mb = lambda: gpu_mb
    app.place_wait = lambda *a, **k: True
    app.max_fit_ctx = lambda m: 16384
    app.on_gpu = lambda m: True
    app.unload_all = lambda keep=None: None
    app.get = lambda p: ({"models": [{"name": n} for n in ("qwen3.8:27b", "qwen3.8:27b-mtp-q4_K_M", "gemma4-31b:latest")]}
                         if p == "/api/tags" else {"models": []})


def run_chat(model="qwen3.8:27b"):
    ev = []
    app.chat({"model": model, "messages": [{"role": "user", "content": "test"}],
              "options": {"tools": True, "monitor": False, "preload": False, "level": "standard", "think": False}}, ev.append)
    return ev


def test_broken_tool_json():
    n = {"v": 0}

    def fake(req, timeout=None):
        n["v"] += 1
        if n["v"] == 1:
            return Fake([{"message": {"content": "Updating the graph."}},
                         {"error": 'invalid arguments in call to tool "kg_add": invalid character \'e\'\nrepair failed to produce valid JSON arguments'}])
        return Fake([{"message": {"content": "Done."}}, {"done": True}])
    setup(fake)
    ev = run_chat()
    assert not [e for e in ev if e["type"] == "error"], "broken tool JSON must not end the chat with an error"
    assert "Done." in "".join(e["text"] for e in ev if e["type"] == "token")
    assert n["v"] == 2


def test_switch_model_when_stuck():
    asked = []

    def fake(req, timeout=None):
        asked.append(req["model"])
        if req["model"] == "qwen3.8:27b":
            return Fake([{"message": {"content": "", "tool_calls": [{"function": {"name": "search_papers", "arguments": {"query": "x"}}}]}}, {"done": True}])
        return Fake([{"message": {"content": "Answer from the second model."}}, {"done": True}])
    setup(fake)
    real = app.run_tool
    app.run_tool = lambda n, a, o: "same result"
    try:
        ev = run_chat()
    finally:
        app.run_tool = real
    assert asked[-1] == "gemma4-31b:latest", asked  # not qwen3.8:27b-mtp (same weights)
    assert any("handing the task to gemma4-31b" in e.get("text", "") for e in ev)
    assert "Answer from the second model." in "".join(e["text"] for e in ev if e["type"] == "token")


def test_no_switch_when_the_other_model_does_not_fit():
    asked = []

    def fake(req, timeout=None):
        asked.append(req["model"])
        if req.get("tools"):
            return Fake([{"message": {"content": "", "tool_calls": [{"function": {"name": "search_papers", "arguments": {"query": "x"}}}]}}, {"done": True}])
        return Fake([{"message": {"content": "Answer from the first model."}}, {"done": True}])
    setup(fake, gpu_mb=4000)
    real = app.run_tool
    app.run_tool = lambda n, a, o: "same result"
    try:
        ev = run_chat()
    finally:
        app.run_tool = real
    assert set(asked) == {"qwen3.8:27b"}, asked
    assert any("not switching: gemma4-31b" in e.get("text", "") for e in ev)  # says why
    assert "Answer from the first model." in "".join(e["text"] for e in ev if e["type"] == "token")  # and still answers


def test_task_stop():
    class FakeApp:
        def chat(self, body, emit):
            for i in range(200):
                emit({"type": "token", "text": f"{i} "})
                time.sleep(0.02)

        def unload_all(self, keep=None):
            pass

        def free_gpu_mb(self):
            return 99999
    assert str(tasks.FILE).startswith(_TMP), tasks.FILE  # i049 temp isolation
    calls = []
    real_run = tasks.subprocess.run
    tasks.subprocess.run = lambda *a, **k: calls.append(a)  # schtasks must never run
    try:
        t = tasks.add("stop test", "in 9h", prompt="count", device="cpu")
    finally:
        tasks.subprocess.run = real_run
    assert not calls, f"timer test touched the real wake task: {calls}"
    try:
        cls = next(v for v in vars(tasks).values() if isinstance(v, type) and hasattr(v, "run") and hasattr(v, "tick"))
        w = cls.__new__(cls)
        w.app, w.running = FakeApp(), None
        th = threading.Thread(target=w.run, args=(t,))
        th.start()
        time.sleep(0.4)
        tasks.stop(t["id"])
        th.join(5)
        assert not th.is_alive()
        x = next(x for x in tasks.listing() if x["id"] == t["id"])
        assert x["runs"][-1]["status"] == "stopped", x["runs"]
        Path(x["runs"][-1]["result"]).unlink(missing_ok=True)
    finally:
        tasks.cancel(t["id"])


def test_paper_reader_needs_path():
    r = app.run_tool("paper_reader", {"mode": "outline"}, {})
    assert "needs path" in r, r


if __name__ == "__main__":
    for f in (test_broken_tool_json, test_switch_model_when_stuck, test_task_stop, test_paper_reader_needs_path):
        f()
        print("ok", f.__name__)
