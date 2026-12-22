"""Timers and background tasks.

A task is a prompt or a harness with a model, a time and an optional repeat. While the app runs, a worker starts
tasks when they are due. Before a task that needs a large model, it unloads the other Ollama models and waits
until the GPU has room (another GPU job, such as a training run, keeps priority; after `gpu_wait_min` it falls back
to the CPU or skips, as set). Results go to ./data/task_results.

If the app is closed, a Windows scheduled task ('LocalResearchBridge wake') starts it in the background at the next
due time; a task with `stop_after` shuts the background app down again when nothing else is due within 30 minutes.
"""
import hashlib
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
# i049: tests (and CI) must never touch the real timers file, results folder or
# the real Windows wake task. Point these at a temp folder and set
# BRIDGE_NO_WAKE=1 before importing; set_wake() then never calls schtasks.
FILE = Path(os.environ["BRIDGE_TASKS_FILE"]) if os.environ.get("BRIDGE_TASKS_FILE") else HERE / "data" / "tasks.json"
RESULTS = Path(os.environ["BRIDGE_TASK_RESULTS"]) if os.environ.get("BRIDGE_TASK_RESULTS") else HERE / "data" / "task_results"
RESULTS.mkdir(parents=True, exist_ok=True)
FILE.parent.mkdir(parents=True, exist_ok=True)
NO_WAKE = os.environ.get("BRIDGE_NO_WAKE") == "1"
WAKE_NAME = "LocalResearchBridge wake"
_lock = threading.Lock()


def _normalise(ts):
    """i048: tolerate legacy records (when instead of due, missing runs) instead of
    crashing every timer; quarantine one bad record, never kill the worker."""
    out = []
    for t in ts if isinstance(ts, list) else []:
        if not isinstance(t, dict):
            continue
        t = dict(t)
        t["due"] = t.get("due") or t.pop("when", None) or t.get("created") or datetime.now().isoformat(timespec="seconds")
        t.setdefault("runs", []); t.setdefault("status", "waiting")
        t.setdefault("repeat_minutes", 0); t.setdefault("model", "muse-glimmer-1.5")
        t.setdefault("options", {}); t.setdefault("prompt", ""); t.setdefault("harness", "")
        try:
            d = datetime.fromisoformat(str(t["due"]).replace("Z", "+00:00"))
            t["due"] = (d.astimezone().replace(tzinfo=None) if d.tzinfo else d).isoformat(timespec="seconds")
        except ValueError:
            t["status"] = "failed"
        out.append(t)
    return out

WARNING = None  # i079/i091: set when tasks.json is damaged; shown in the UI/tool, never silent
_corrupt_hash = None
_corrupt_backup = None  # Path of the preserved byte-for-byte copy of the damaged file


class TimersDamaged(RuntimeError):
    """i091: the timers file on disk is damaged. Raised instead of ever
    replacing it: the old timers survive in the damaged file (and its
    preserved .corrupt-* copy) until the user recovers them."""


def _damaged_error():
    name = _corrupt_backup.name if _corrupt_backup else "tasks.json.corrupt-*"
    return (f"timers file is damaged and was NOT overwritten; the damaged copy is "
            f"preserved as {name}. Recover the timers (Timers tab -> Recover) "
            f"before adding, cancelling or running timers.")


def warning():
    return WARNING


def _load():
    """i079: a corrupt timers file is backed up byte-for-byte and warned
    about, never silently treated as 'no timers' (the next save would have
    erased every timer). The backup is made once per corrupt content, so
    the 20 s worker tick does not spam copies."""
    global WARNING, _corrupt_hash, _corrupt_backup
    if not FILE.exists():
        WARNING = None
        return []
    raw = b""
    try:
        raw = FILE.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, list):
            raise ValueError("tasks file is not a list")
    except (OSError, ValueError, UnicodeDecodeError) as e:
        h = hashlib.sha256(raw).hexdigest()
        if h != _corrupt_hash:
            _corrupt_hash = h
            # i091: preserved copy, named with the content hash so a second
            # damaged state in the same second never overwrites the first.
            backup = FILE.with_name(FILE.name + ".corrupt-"
                                    + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + h[:8])
            try:
                if not backup.exists():
                    backup.write_bytes(raw)
                _corrupt_backup = backup
            except OSError:
                _corrupt_backup = None
            print(f"WARNING: timers file {FILE} is damaged ({e}); preserved copy: "
                  f"{_corrupt_backup}; timers are paused and the file will not be "
                  "overwritten until it is recovered", flush=True)
        WARNING = {"error": _damaged_error(), "file": str(FILE),
                   "backup": _corrupt_backup.name if _corrupt_backup else "",
                   "recoverable": True}
        return []
    WARNING, _corrupt_hash, _corrupt_backup = None, None, None
    return _normalise(data)


def _on_disk_damaged():
    """True if the timers file currently on disk cannot be parsed as a list.
    Checked at save time (not only load time) so no code path -- add, cancel,
    worker update, run completion -- can ever replace a damaged file."""
    if not FILE.exists():
        return False
    try:
        return not isinstance(json.loads(FILE.read_bytes().decode("utf-8")), list)
    except (OSError, ValueError, UnicodeDecodeError):
        return True


def _save(ts, _recovery=False):
    """i079/i091: atomic save (unique tmp file in the same folder + fsync +
    os.replace), so a crash mid-write cannot leave a half-written timers
    file. Refuses outright while the file on disk is damaged, except for
    recover() itself (_recovery=True, after the damaged bytes are preserved)."""
    if not _recovery and _on_disk_damaged():
        _load()  # refresh WARNING / preserved copy
        raise TimersDamaged(_damaged_error())
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_name(FILE.name + ".tmp-" + uuid.uuid4().hex[:8])
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(ts, indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, FILE)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _salvage(raw):
    """Best-effort recovery: pull every complete timer object out of damaged
    bytes (e.g. a truncated list keeps its finished records)."""
    text = raw.decode("utf-8", "replace")
    dec, out, seen, i = json.JSONDecoder(), [], set(), 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        i = end
        if isinstance(obj, dict) and obj.get("id") and (obj.get("due") or obj.get("when")) \
                and obj["id"] not in seen:
            seen.add(obj["id"])
            out.append(obj)
    return _normalise(out)


def _log_recovery(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} i091 {msg}"
    print(line, flush=True)
    try:
        with open(FILE.parent / "timers-recovery.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def recover(action="salvage"):
    """i091 recovery, only ever called from the user's Restore button.
    action='salvage': keep every complete timer record found in the damaged
    file. action='empty': explicit user choice to start with no timers.
    Either way the damaged bytes stay preserved in tasks.json.corrupt-* and
    the new file is written atomically; the recovery is logged."""
    with _lock:
        _load()
        if not WARNING:
            return {"ok": True, "recovered": len(_load()), "message": "timers file is healthy; nothing to recover"}
        raw = FILE.read_bytes() if FILE.exists() else b""
        preserved = _corrupt_backup
        if preserved is None or not preserved.exists():
            h = hashlib.sha256(raw).hexdigest()
            preserved = FILE.with_name(FILE.name + ".corrupt-"
                                       + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + h[:8])
            preserved.write_bytes(raw)  # never lose the damaged original
        if action == "empty":
            ts = []
        elif action == "salvage":
            ts = _salvage(raw)
        else:
            return {"ok": False, "error": f"unknown recovery action {action!r}; use 'salvage' or 'empty'"}
        _save(ts, _recovery=True)
        globals()["WARNING"] = None
        globals()["_corrupt_hash"] = None
        globals()["_corrupt_backup"] = None
        _log_recovery(f"recovered {len(ts)} timer(s) via {action}; damaged file preserved as {preserved.name}")
    try:
        set_wake()
    except Exception:
        pass
    return {"ok": True, "recovered": len(ts), "preserved": preserved.name,
            "message": f"Recovered {len(ts)} timer(s). The damaged file is preserved as "
                       f"{preserved.name} and the recovery was logged in timers-recovery.log."}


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
        if WARNING:  # i091: never replace a damaged timers file with just this one
            raise TimersDamaged(_damaged_error())
        ts.append(t)
        _save(ts)
    try:
        set_wake()
    except Exception:
        pass  # i048: saved timer must not report failure
    return t


STOP = set()  # ids of running tasks the user asked to stop


class Stopped(Exception):
    """The user pressed Stop on a running task."""


def stop(tid):
    STOP.add(tid)


def cancel(tid):
    with _lock:
        loaded = _load()
        if WARNING:  # i091: cancelling must not erase a damaged file either
            raise TimersDamaged(_damaged_error())
        ts = [t for t in loaded if t["id"] != tid]
        _save(ts)
    try:
        set_wake()
    except Exception:
        pass


def listing():
    return _load()


def set_wake():
    """Keep one Windows scheduled task that starts the app (in the background) at the next due time.
    i049: with BRIDGE_NO_WAKE=1 (tests/CI) this is a no-op and schtasks is never run,
    so a test can never create, move or delete the user's real wake task."""
    if NO_WAKE or os.environ.get("BRIDGE_NO_WAKE") == "1":
        return None
    loaded = _load()
    if WARNING:  # i091: an empty list here means "damaged", not "no timers":
        return None  # leave the Windows wake task exactly as it is
    due = sorted(t["due"] for t in loaded if t.get("status") == "waiting" and t.get("due"))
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
            if WARNING:  # i091: paused until recovered; run nothing, save nothing
                return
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
            try:
                _save(ts)
            except TimersDamaged as e:  # i091: file damaged mid-run; keep it, log it
                print("task worker:", e, flush=True)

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
        status_override = None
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
                if isinstance(result, dict) and result.get("deferred_goal_busy"):
                    status_override = "deferred"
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
                        mins = 60 if status_override == "deferred" else x["repeat_minutes"]  # i048 retry busy day
                        x["due"] = (datetime.now() + timedelta(minutes=mins)).isoformat(timespec="seconds")
                        x["status"] = "waiting"
                    else:
                        x["status"] = status
            try:
                _save(ts)
            except TimersDamaged as e:  # i091: result file is saved; timers file stays damaged-but-preserved
                print("task worker:", e, flush=True)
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
        try:
            t = add(a["title"], a.get("when") or "now", a["prompt"], a.get("harness", ""), a.get("model") or opts.get("model") or "muse-glimmer-1.5",
                    a.get("repeat_minutes", 0), min_gpu_mb=a.get("min_gpu_mb", 0), stop_after=a.get("stop_after", False),
                    options=inherit)
        except TimersDamaged as e:  # i091: tell the model plainly; do not retry around it
            return {"error": str(e)}
        return {"scheduled": t["id"], "due": t["due"]}
    if name == "list_timers":
        out = []
        for t in listing():
            last = t["runs"][-1] if t.get("runs") else None
            if last and Path(last["result"]).exists():
                last = dict(last, text=Path(last["result"]).read_text(encoding="utf-8")[-1500:])
            out.append({k: t.get(k) for k in ("id", "title", "due", "status", "repeat_minutes", "model")} | {"last": last})
        if WARNING:
            out.insert(0, {"warning": WARNING["error"]})
        return out
    if name == "cancel_timer":
        try:
            cancel(a["id"])
        except TimersDamaged as e:
            return {"error": str(e)}
        return "cancelled"
    raise KeyError(name)
