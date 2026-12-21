"""Timers and background tasks.

A task is a prompt or a harness with a model, a time and an optional repeat. While the app runs, a worker starts
tasks when they are due. Before a task that needs a large model, it unloads the other Ollama models and waits
until the GPU has room (another GPU job, such as a training run, keeps priority; after `gpu_wait_min` it falls back
to the CPU or skips, as set). Results go to ./data/task_results.

If the app is closed, a Windows scheduled task ('LocalResearchBridge wake') starts it in the background at the next
due time; a task with `stop_after` shuts the background app down again when nothing else is due within 30 minutes.
"""
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import platform_util as plat

HERE = Path(__file__).resolve().parent
FILE = HERE / "data" / "tasks.json"
RESULTS = HERE / "data" / "task_results"
RESULTS.mkdir(parents=True, exist_ok=True)
WAKE_NAME = "LocalResearchBridge wake"
_lock = threading.Lock()


def _load():
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else []


def _save(ts):
    FILE.write_text(json.dumps(ts, indent=1), encoding="utf-8")


def parse_when(when):
    """'in 30m', 'in 2h', 'in 1d', 'HH:MM' (today or tomorrow), or ISO 'YYYY-MM-DDTHH:MM'."""
    w = str(when).strip().lower()
    now = datetime.now()
    if w in ("now", "asap", "", "in 0m"):
        return now
    if w.startswith("in "):
        import re
        m = re.fullmatch(r"([\d.]+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)", w[3:])
        if not m:
            raise ValueError(f"cannot understand 'in {w[3:]}'; use e.g. 'in 30m', 'in 2h', 'in 1d'")
        n, unit = float(m.group(1)), m.group(2)
        key = "seconds" if unit.startswith("s") else "minutes" if unit.startswith("m") else "hours" if unit.startswith(("h", "hr")) else "days"
        return now + timedelta(**{key: n})
    if len(w) == 5 and w[2] == ":":
        t = now.replace(hour=int(w[:2]), minute=int(w[3:]), second=0, microsecond=0)
        return t if t > now else t + timedelta(days=1)
    return datetime.fromisoformat(when)


def add(title, when, prompt="", harness="", model="muse-glimmer-1.5", repeat_minutes=0, device="auto",
        min_gpu_mb=0, gpu_wait_min=120, if_no_gpu="cpu", stop_after=False, unload_others=True, options=None):
    t = {"id": uuid.uuid4().hex[:8], "title": title, "due": parse_when(when).isoformat(timespec="seconds"),
         "prompt": prompt, "harness": harness, "model": model, "repeat_minutes": int(repeat_minutes or 0),
         "device": device, "min_gpu_mb": int(min_gpu_mb or 0), "gpu_wait_min": int(gpu_wait_min), "if_no_gpu": if_no_gpu,
         "stop_after": bool(stop_after), "unload_others": bool(unload_others), "options": options or {},
         "status": "waiting", "runs": [], "created": datetime.now().isoformat(timespec="seconds")}
    with _lock:
        ts = _load()
        ts.append(t)
        _save(ts)
    set_wake()
    return t


STOP = set()  # ids of running tasks the user asked to stop


class Stopped(Exception):
    """The user pressed Stop on a running task."""


def stop(tid):
    STOP.add(tid)


def cancel(tid):
    with _lock:
        ts = [t for t in _load() if t["id"] != tid]
        _save(ts)
    set_wake()


def listing():
    return _load()


def set_wake():
    """Keep one Windows scheduled task that starts the app (in the background) at the next due time."""
    due = sorted(t["due"] for t in _load() if t["status"] in ("waiting",))
    if not plat.IS_WIN:  # no Task Scheduler: timers fire while the server runs (keep it running, or use launchd/cron)
        return None
    if not due:
        subprocess.run(["schtasks", "/Delete", "/TN", WAKE_NAME, "/F"], capture_output=True)
        return None
    nxt = datetime.fromisoformat(due[0])
    if nxt < datetime.now() + timedelta(minutes=1):
        nxt = datetime.now() + timedelta(minutes=1)
    pyw = HERE / ".venv" / "Scripts" / "pythonw.exe"
    cmd = f'"{pyw}" "{HERE / "launcher.py"}" --headless'
    r = subprocess.run(["schtasks", "/Create", "/TN", WAKE_NAME, "/SC", "ONCE", "/SD", nxt.strftime("%d/%m/%Y"),
                        "/ST", nxt.strftime("%H:%M"), "/TR", cmd, "/F"], capture_output=True, text=True)
    if r.returncode != 0:  # date format follows the system locale
        subprocess.run(["schtasks", "/Create", "/TN", WAKE_NAME, "/SC", "ONCE", "/SD", nxt.strftime("%m/%d/%Y"),
                        "/ST", nxt.strftime("%H:%M"), "/TR", cmd, "/F"], capture_output=True, text=True)
    return nxt.isoformat(timespec="minutes")


class Worker:
    def __init__(self, app):
        self.app = app  # module with chat, run_harness, place, free_gpu_mb, unload_all, get
        self.running = None
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                self.tick()
            except Exception as e:
                print("task worker:", e, flush=True)
            time.sleep(20)

    def tick(self):
        now = datetime.now()
        with _lock:
            ts = _load()
            due = [t for t in ts if t["status"] == "waiting" and datetime.fromisoformat(t["due"]) <= now]
        for t in due:
            self.run(t)
        if any(t.get("stop_after") for t in due) and os.environ.get("BRIDGE_HEADLESS") == "1":
            soon = [t for t in _load() if t["status"] == "waiting" and datetime.fromisoformat(t["due"]) < now + timedelta(minutes=30)]
            if not soon:
                set_wake()
                os._exit(0)  # turn itself off; the wake task starts it again for the next timer

    def _update(self, tid, **kw):
        with _lock:
            ts = _load()
            for t in ts:
                if t["id"] == tid:
                    t.update(kw)
            _save(ts)

    def run(self, t):
        self.running = t["id"]
        self._update(t["id"], status="running")
        log = []
        STOP.discard(t["id"])

        def emit(ev):
            if t["id"] in STOP:
                raise Stopped()
            log.append(ev)
        start = time.time()
        device = t["device"]
        try:
            if t.get("min_gpu_mb") or device == "gpu":
                need = t.get("min_gpu_mb") or 0
                if t.get("unload_others"):
                    self.app.unload_all(keep=t["model"])
                waited = 0
                while self.app.free_gpu_mb() < need and waited < t["gpu_wait_min"] * 60:
                    time.sleep(30)
                    waited += 30
                if self.app.free_gpu_mb() < need:
                    if t["if_no_gpu"] == "skip":
                        raise RuntimeError(f"GPU did not have {need} MB free within {t['gpu_wait_min']} min; skipped")
                    device = "cpu"
                else:
                    device = "gpu"
            opts = dict(t.get("options") or {}, device=device, unattended=True)
            if opts.get("kind") == "knowledge_growth":  # i033: deterministic CPU job, no model/GPU contention
                import knowledge_growth
                result = knowledge_growth.run_once(cap=int(opts.get("cap") or 10), force=bool(opts.get("force")))
                emit({"type": "token", "text": json.dumps(result, indent=1)})
            elif t.get("harness"):
                self.app.run_harness({"harness": t["harness"], "task": t["prompt"], "model": t["model"], "options": opts}, emit)
            else:
                self.app.chat({"model": t["model"], "messages": [{"role": "user", "content": t["prompt"]}], "options": opts}, emit)
            status = "done"
        except Stopped:
            log.append({"type": "error", "text": "stopped by the user"})
            status = "stopped"
        except Exception as e:
            log.append({"type": "error", "text": f"{type(e).__name__}: {e}"})
            status = "failed"
        finally:
            if t.get("min_gpu_mb") or device == "gpu":
                self.app.unload_all()  # give the GPU back
        text = "".join(e.get("text", "") for e in log if e["type"] == "token")
        tools = [f"- {e['name']} {json.dumps(e.get('args', {}))[:200]}" for e in log if e["type"] == "tool_call"]
        errs = [e["text"] for e in log if e["type"] == "error"]
        out = RESULTS / f"{datetime.now():%Y%m%d-%H%M}_{t['id']}.md"
        out.write_text(f"# {t['title']}\n\n{datetime.now():%Y-%m-%d %H:%M}, {t['model']} on {device}, "
                       f"{(time.time() - start) / 60:.1f} min, {status}\n\n## Task\n{t['prompt']}\n\n## Result\n{text}\n\n"
                       + ("## Tools used\n" + "\n".join(tools) + "\n\n" if tools else "")
                       + ("## Errors\n" + "\n".join(errs) + "\n" if errs else ""), encoding="utf-8")
        run = {"at": datetime.now().isoformat(timespec="seconds"), "status": status, "result": str(out), "device": device}
        with _lock:
            ts = _load()
            for x in ts:
                if x["id"] == t["id"]:
                    x["runs"].append(run)
                    if x["repeat_minutes"] and status != "stopped":
                        x["due"] = (datetime.now() + timedelta(minutes=x["repeat_minutes"])).isoformat(timespec="seconds")
                        x["status"] = "waiting"
                    else:
                        x["status"] = status
            _save(ts)
        self.running = None
        STOP.discard(t["id"])
        set_wake()


TOOLS = [
    {"type": "function", "function": {"name": "set_timer", "description": "Schedule yourself a background job: a prompt (or a harness, with the prompt as its task) that runs on its own, now or later, once or repeating, with your current settings. Use it to split long work into jobs, to continue work later, to re-check something periodically, or to wait for the GPU. when: 'now', 'in 30m', 'in 2h', '23:30' or ISO time. Results are saved and can be read with list_timers.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "when": {"type": "string"}, "prompt": {"type": "string"},
                    "harness": {"type": "string"}, "model": {"type": "string"}, "repeat_minutes": {"type": "integer"},
                    "min_gpu_mb": {"type": "integer", "description": "wait until this much GPU memory is free (0 = no GPU needed)"},
                    "stop_after": {"type": "boolean", "description": "if the app was started by a timer, shut it down afterwards"}},
                    "required": ["title", "when", "prompt"]}}},
    {"type": "function", "function": {"name": "list_timers", "description": "List scheduled tasks and their last results.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "cancel_timer", "description": "Cancel a scheduled task by id.",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}},
]


def run_tool(name, a, opts=None):
    opts = opts or {}
    if name == "set_timer":
        inherit = {k: opts[k] for k in ("level", "code", "approval", "project", "skills", "tools", "browser") if k in opts}
        if inherit.get("code"):
            inherit["approval"] = "auto"  # nobody is there to click Yes; deletes, pushes and resets are still refused
        t = add(a["title"], a.get("when") or "now", a["prompt"], a.get("harness", ""), a.get("model") or opts.get("model") or "muse-glimmer-1.5",
                a.get("repeat_minutes", 0), min_gpu_mb=a.get("min_gpu_mb", 0), stop_after=a.get("stop_after", False),
                options=inherit)
        return {"scheduled": t["id"], "due": t["due"]}
    if name == "list_timers":
        out = []
        for t in listing():
            last = t["runs"][-1] if t["runs"] else None
            if last and Path(last["result"]).exists():
                last = dict(last, text=Path(last["result"]).read_text(encoding="utf-8")[-1500:])
            out.append({k: t[k] for k in ("id", "title", "due", "status", "repeat_minutes", "model")} | {"last": last})
        return out
    if name == "cancel_timer":
        cancel(a["id"])
        return "cancelled"
    raise KeyError(name)
