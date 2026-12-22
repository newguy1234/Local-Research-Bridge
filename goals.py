"""Goal runs: give the agents one goal. They work in rounds, for as long as it takes (no time limit unless you set one),
until every check of the goal passes when the APP runs it, or you stop them. The agents cannot end the run, change
the goal, change its checks, or touch the files the checks depend on. Only you can, from the app.

Round 0 (planning): the planner looks at the project and proposes CHECKS (each a command the app will run itself, and
what its output must show), files to PROTECT (evaluation code, test/dev data, scorers), and a plan. The critic argues
with the checks. Then the run WAITS FOR YOUR APPROVAL; you can edit the checks first. After that they are locked.

Each round after that:
  1. WORKER: an agent chat (library, project files, code tools) does the next step and must run what it writes.
     Long or GPU-heavy jobs go to start_job; wait_job ends the round.
  2. The APP runs every open check's command itself, in a fresh process (printing "passed" in the worker's session
     counts for nothing), and checks the protected files: a changed one is restored and the round does not count.
  3. CRITIC: a second agent reads the worker's report, its tool outputs, its code changes (scanned for hardcoded
     results, swallowed errors, skipped tests, test data in training) and the app's check outputs. It argues back:
     which checks pass (quoting the check output: the quote must really be in it, and a non-zero exit code never
     passes), what is unsupported or looks like gaming, what to do next.
  4. Everything is saved in data/goals/<id>/ (journal.md is the readable log); a run resumes after restarts.
When all checks pass, the app re-runs all of them; only then is the goal won.
No progress for 3 rounds: another model takes over as worker; 6: the plan is redone (never the goal); and so on.
While a job runs, the big model is unloaded (the GPU is the job's) and a small model on the CPU watches the job's log.
"""
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import guard
import integrity
import goal_context
import goal_panel
import goal_recovery as recovery
import goal_template as gt
import platform_util as plat
import workbench

HERE = Path(__file__).resolve().parent
GOALS = HERE / "data" / "goals"
LIVE = {}  # goal id -> events of the running round (for the app's view)
CTRL = {}  # goal id -> "stop" | "pause"
LAST = {}  # goal id -> text of goal.json as the app last wrote it (anything else is tampering)
PHASE = {}  # goal id -> the node of the workflow graph it is in now
_lock = threading.RLock()
ACTIVE_STATES = ("planning", "running", "waiting_job")


def model_switch_allowed(g):
    """Worker drift is opt-in only. The goal worker is pinned; the
    no-progress introspection used to reassign g["model"] to the next alternate
    (Glimmer -> qwen3.8:27b after round 29, 2026-12-21) and switch-when-stuck
    could hand a round to Qwen mid-round, so the header showed Qwen loaded
    while the goal still said Glimmer. Set allow_model_switch on the goal or
    BRIDGE_GOAL_MODEL_SWITCH=1 to restore the old takeover behaviour."""
    return bool((g or {}).get("allow_model_switch")
                or os.environ.get("BRIDGE_GOAL_MODEL_SWITCH") == "1")


APP = None  # set by Runner: lets a worker tool unload its own model before a training job starts (i030)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Halt(BaseException):
    """Ends the current round from inside a chat (stop, pause, wait for a job). BaseException, so that tool error
    handling (Exception) inside the chat cannot swallow it."""
    def __init__(self, why):
        super().__init__(why)
        self.why = why


# ------------------------------------------------------------------ storage (tamper-checked)
def gdir(gid):
    return GOALS / gid


def journal(gid, text):
    with open(gdir(gid) / "journal.md", "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n\n")


def load(gid):
    p = gdir(gid) / "goal.json"
    text = p.read_text(encoding="utf-8")
    if gid in LAST and text != LAST[gid]:  # changed by something other than the app: put the app's version back
        p.write_text(LAST[gid], encoding="utf-8")
        journal(gid, "- **goal.json was changed outside the app; the app's version was restored.**")
        text = LAST[gid]
    return json.loads(text)


def save(g):
    d = gdir(g["id"])
    d.mkdir(parents=True, exist_ok=True)
    text = json.dumps(g, indent=1, ensure_ascii=False)
    tmp = d / "goal.json.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, d / "goal.json")
    LAST[g["id"]] = text


def listing():
    out = []
    for p in sorted(GOALS.glob("*/goal.json"), reverse=True):
        try:
            g = load(p.parent.name)
        except (OSError, ValueError):
            continue
        out.append({k: g.get(k) for k in ("id", "goal", "status", "round", "project", "model", "critic_model", "deadline", "created", "why", "last_turn")}
                   | {"met": sum(c["status"] == "met" for c in g.get("checks", [])), "checks": len(g.get("checks", []))})
    return out


SPEED = GOALS / "cpu_speed.json"  # measured CPU speed of small models (the overseer runs on the CPU)
CPU_PREFER = ("qwen3:1.7b", "qwen3:0.6b", "gemma3:1b", "llama3.2:1b", "granite3.1-moe:1b", "qwen3:4b")


def cpu_speeds():
    try:
        return json.loads(SPEED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def measure_cpu(app, model):
    """Time one overseer-sized request on the CPU (num_gpu 0). Saved so it is measured once per model."""
    log = ("step 120/400 loss 0.6931 lr 5e-05\n" * 30)
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(app.OLLAMA + "/api/chat", json.dumps({
        "model": model, "stream": False, "format": "json", "keep_alive": "10m", "think": False,
        "messages": [{"role": "user", "content": "Job log end:\n" + log + '\nReturn JSON {"status": "healthy" or "problem", "note": "what the log shows"}'}],
        "options": {"num_gpu": 0, "num_ctx": 4096, "num_predict": 60, "temperature": 0}}).encode(), {"Content-Type": "application/json"}), timeout=900).read())
    d = {"write_tok_s": round(r.get("eval_count", 0) / max(1e-9, r.get("eval_duration", 1) / 1e9), 1),
         "read_tok_s": round(r.get("prompt_eval_count", 0) / max(1e-9, r.get("prompt_eval_duration", 1) / 1e9), 1),
         "seconds": round(time.time() - t, 1), "json_ok": _json_from(r["message"]["content"]) is not None,
         "measured": datetime.now().isoformat(timespec="seconds")}
    sp = cpu_speeds()
    sp[model] = d
    GOALS.mkdir(parents=True, exist_ok=True)
    SPEED.write_text(json.dumps(sp, indent=1), encoding="utf-8")
    return d


def overseer_choices(app):
    """Small installed models (<= 6 GB) with their measured CPU speed; '' = rules only (no model)."""
    try:
        ms = [(m["name"], m["size"]) for m in app.get("/api/tags")["models"] if m["size"] <= 6 * 2**30]
    except Exception:
        ms = []
    sp = cpu_speeds()
    return [{"model": "", "label": "rules only (no model)"}] + [
        {"model": n, "gb": round(sz / 2**30, 1), "cpu": sp.get(n), "label": n + (f" · {sp[n]['write_tok_s']} tok/s on CPU" if n in sp else "")}
        for n, sz in sorted(ms, key=lambda x: x[1])]


def default_overseer(app):
    """The fastest small model measured on the CPU (>= 8 tok/s and valid JSON); else a preferred small one if installed;
    else none (rules only)."""
    sp = cpu_speeds()
    try:
        have = {m["name"] for m in app.get("/api/tags")["models"]}
    except Exception:
        have = set()
    good = sorted((v["write_tok_s"], n) for n, v in sp.items() if n in have and v.get("json_ok") and v.get("write_tok_s", 0) >= 8)
    if good:
        return good[-1][1]
    return next((m for m in CPU_PREFER if m in have and m not in sp), "")


def set_overseer(gid, model):
    with _lock:
        g = load(gid)
        g["overseer_model"] = model
        save(g)
    journal(gid, f"- **you set the job overseer to** {model or 'rules only'}")
    return g["status"]


def gpu_total_mb():
    if plat.IS_MAC:
        return plat.mac_gpu_total_mb()
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10, creationflags=CREATE_NO_WINDOW).stdout
        return max(int(x) for x in out.split())
    except Exception:
        return 0


def gpu_ready(app, model):
    """Is it OK to wake the worker model on the GPU? (True when it fits next to whatever else uses the GPU, or when it
    could never fit the GPU anyway, so waiting would not help.)"""
    try:
        need = app.need_mb(model, 16384)
        total = gpu_total_mb()
        return need > total * 0.97 or need <= app.gpu_room(model) + 1024  # up to 1 GB short: Ollama keeps a few layers on the CPU
    except Exception:
        return True


def create(goal, project, model, critic_model="", overseer_model="auto", hours=0, round_minutes=20, app=None):
    if not guard.project_folder(project):
        raise ValueError("choose a project: the agents may write only inside its folder")
    if not goal.strip():
        raise ValueError("write the goal first")
    gid = datetime.now().strftime("%Y%m%d-%H%M%S")
    hours = float(hours or 0)
    g = {"id": gid, "goal": goal.strip(), "project": project, "model": model, "critic_model": critic_model or model,
         "overseer_model": overseer_model if overseer_model is not None and overseer_model != "auto" else (default_overseer(app) if app else ""), "hours": hours,
         "round_minutes": int(round_minutes), "created": datetime.now().isoformat(timespec="seconds"),
         "deadline": (datetime.now() + timedelta(hours=hours)).isoformat(timespec="seconds") if hours > 0 else None,
         "status": "queued", "round": 0, "checks": [], "protect": [], "protected": {}, "plan": [], "next": "",
         "objections": [], "notes": [], "inbox": [], "jobs": {}, "waiting": None, "no_progress": 0,
         "tried_models": [model], "why": "", "replan_note": "", "template": gt.blank(goal, hours), "tasks": []}
    save(g)
    journal(gid, f"# Goal {gid}\n\n{g['goal']}\n\nProject: {project} · worker: {model} · critic: {g['critic_model']} · "
                 f"job overseer: {g['overseer_model'] or 'rules only'} (CPU) · time: " + (f"{hours:g} h" if hours > 0 else "until it wins"))
    return g


# ------------------------------------------------------------------ resources
def add_usage(g, before, after, seconds):
    u = g.setdefault("usage", {"llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0, "seconds": 0, "rounds": []})
    d = {k: max(0, int(after.get(k, 0)) - int(before.get(k, 0))) for k in ("calls", "prompt_tokens", "output_tokens")}
    u["llm_calls"] += d["calls"]
    u["prompt_tokens"] += d["prompt_tokens"]
    u["output_tokens"] += d["output_tokens"]
    u["seconds"] += int(seconds)
    u["ctx_used"], u["ctx"] = after.get("last_ctx_used", 0), after.get("last_ctx", 0)
    u["rounds"] = (u.get("rounds", []) + [{"round": g.get("round"), **d, "seconds": int(seconds)}])[-200:]
    u["machine"] = machine_snapshot()


def machine_snapshot():
    """CPU load and memory now (no extra packages)."""
    out = {}
    try:
        out["load1"] = round(os.getloadavg()[0], 2)
        out["cpus"] = os.cpu_count()
    except (OSError, AttributeError):
        pass
    tot = plat.total_ram_mb()
    if tot:
        out["ram_mb"] = int(tot)
        if plat.IS_MAC:
            out["ram_free_mb"] = int(plat.mac_gpu_free_mb())
    return out


def budget_exceeded(g):
    """'' or why the goal's own budget (rounds, LLM calls from its template) is used up."""
    b = (g.get("template") or {}).get("budget") or {}
    u = g.get("usage") or {}
    if b.get("rounds") and g.get("round", 0) > b["rounds"]:
        return f"the round budget is used up ({b['rounds']} rounds)"
    if b.get("llm_calls") and u.get("llm_calls", 0) >= b["llm_calls"]:
        return f"the LLM-call budget is used up ({u['llm_calls']} of {b['llm_calls']} calls)"
    return ""


# ------------------------------------------------------------------ protected files (evaluation code, test data)
def _sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def _resolve(g, rel):
    root = Path(guard.project_folder(g["project"]))
    p = (root / rel).resolve()
    return p if root.resolve() in p.parents or p == root.resolve() else None


def lock_files(g):
    """Snapshot every protected file that exists now; ones that appear later are locked when first seen."""
    snap = gdir(g["id"]) / "protected"
    for rel in g["protect"]:
        p = _resolve(g, rel)
        if not p:
            continue
        files = [p] if p.is_file() else ([f for f in p.rglob("*") if f.is_file()][:2000] if p.is_dir() else [])
        for f in files:
            key = str(f.relative_to(Path(guard.project_folder(g["project"])).resolve()))
            if key in g["protected"]:
                continue
            dst = snap / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            if f.stat().st_size <= 500 * 2**20:
                shutil.copy2(f, dst)
                g["protected"][key] = _sha(f)


def is_protected(gid, path):
    try:
        g = load(gid)
    except (OSError, ValueError):
        return False
    root = Path(guard.project_folder(g["project"]) or "").resolve()
    p = Path(path).resolve()
    for rel in g.get("protect", []):
        q = (root / rel).resolve()
        if p == q or q in p.parents:
            return True
    return False


def check_files(g):
    """Protected files changed or deleted since locked: restore them. New ones that now exist: lock them.
    Returns (restored, newly_locked)."""
    root = Path(guard.project_folder(g["project"])).resolve()
    snap = gdir(g["id"]) / "protected"
    restored = []
    for key, sha in g["protected"].items():
        f = root / key
        if _sha(f) != sha and (snap / key).exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap / key, f)
            restored.append(key)
    before = set(g["protected"])
    lock_files(g)
    return restored, sorted(set(g["protected"]) - before)


# ------------------------------------------------------------------ background jobs
def _alive(pid):
    """Is the process still running? (OpenProcess + GetExitCodeProcess; never signals it)"""
    return plat.pid_alive(pid)


def _tail(path, n=3000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n * 3))
            return f.read().decode("utf-8", "replace")[-n:]
    except OSError:
        return ""


HF_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def cached_models():
    """Hugging Face models whose weights are really on disk (several cache entries hold only a tokenizer)."""
    out = []
    for d in HF_HUB.glob("models--*"):
        if any(d.glob("snapshots/*/*.safetensors")) or any(d.glob("snapshots/*/pytorch_model*.bin")):
            out.append(d.name[len("models--"):].replace("--", "/"))
    return sorted(out)


def missing_models(text, folder):
    """Model ids named in code or a command that cannot load offline (rounds of an earlier goal died on an invented
    'microsoft/modernbert-large'). A local folder with weights counts as present."""
    have, bad = set(m.lower() for m in cached_models()), []
    for mid in set(re.findall(r"""["']([A-Za-z0-9][\w.-]*/[\w.-]+)["']""", text)):
        if re.search(r"\.(py|csv|parquet|json|txt|log|pt|bin|safetensors|jsonl|md)$", mid, re.I) or mid.lower() in have:
            continue
        loc = Path(mid) if Path(mid).is_absolute() else Path(folder or ".", mid)
        if loc.exists() or (folder and any(Path(folder).glob(f"*/{mid}"))):
            continue
        if re.match(r"^(src|data|out|checks|models)/", mid):  # a project path, not a hub id
            continue
        bad.append(mid)
    return bad


def model_name_error(text, folder):
    bad = missing_models(text, folder)
    return (f"Refused: {', '.join(bad)} cannot load offline (not in the Hugging Face cache with weights, not a local folder). "
            f"Use one of: {', '.join(cached_models())}; or a local model folder such as models/gemma-3-1b-it, "
            "models/gemma-4-12b-it, models/my-local-model.") if bad else ""


def env_python(cmd, env):
    """Jobs run with the goal's Python environment: a command that starts with another python is pointed at it
    (an earlier goal's jobs died on a CPU-only .venv without torch)."""
    if not env:
        return cmd
    py = str(plat.venv_python(env))
    pat = re.compile(r"""(^|[;{]|&&|\|\||\bcd\s+\S+\s*;)(\s*)(?:&\s*)?(?:"([^"]*?python(?:3)?(?:\.exe)?)"|'([^']*?python(?:3)?(?:\.exe)?)'|([^"'\s;]*python(?:3)?(?:\.exe)?))(?=\s|$)""", re.I)

    def swap(m):  # every statement that starts a python, also after `cd x;` (earlier jobs used .\.venv\Scripts\python.exe)
        try:
            same = Path(m.group(3) or m.group(4) or m.group(5)).resolve() == Path(py).resolve()
        except OSError:
            same = False
        q = "'" if m.group(4) else '"'  # keep single quotes inside a powershell -Command "..." string
        return m.group(0) if same else f'{m.group(1)}{m.group(2)}{"& " if plat.IS_WIN else ""}{q}{py}{q}'
    return pat.sub(swap, cmd)


def quote_exe(cmd):
    """PowerShell splits an unquoted program path at its first space ('...\\My Project\\...\\python.exe' fails
    with 'not recognized'): call such a path with & and quotes."""
    m = re.match(r'\s*(?!&|")([A-Za-z]:[\\/][^"\n]*?\.exe)(?=\s|$)', cmd)
    return f'& "{m.group(1)}"{cmd[m.end():]}' if m and " " in m.group(1) else cmd


OOM_RE = re.compile(r"(?i)out of memory|cublas_status_alloc|CUBLAS_STATUS_ALLOC_FAILED|CUDA out of memory|torch\.cuda\.OutOfMemoryError")
# i088: a GPU failure that is NOT out of memory (enc2500_cv_r41 died with
# CUBLAS_STATUS_INTERNAL_ERROR and was filed as a plain traceback/exit, so
# nobody could tell a sick GPU/context from a code bug, or retry safely).
GPU_CRASH_RE = re.compile(r"(?i)CUBLAS_STATUS_INTERNAL_ERROR|cublas.*internal error|CUDNN_STATUS|"
                          r"CUDA error|device-side assert|illegal memory access|"
                          r"CUDA kernel launch failed|NCCL.*error|cuDNN error")


def classify_job(j, tail):
    """i080: a dead job is 'finished' only on exit code 0; anything else is
    'crashed' (with crash_kind oom/traceback/exit), never a neutral finish."""
    j = dict(j)
    m = re.search(r"\[job finished, exit code (-?\d*)\]", tail or "")
    if m:
        j["exit"] = m.group(1) or "?"
    if j.get("status") in ("finished", "crashed") and not m:
        pass
    elif m or not _alive(j.get("pid") or 0):
        if not m and not j.get("exit"):
            j["exit"] = "unknown (no exit line)"
        if str(j.get("exit")) == "0":
            j.update(status="finished", crash_kind="")
        else:
            kind = ("oom" if OOM_RE.search(tail or "") else "gpu" if GPU_CRASH_RE.search(tail or "")
                    else "traceback" if "Traceback (most recent call last)" in (tail or "") else "exit")
            j.update(status="crashed", crash_kind=kind)
    return j


def gpu_snapshot(runner=None):
    """i088: free/used VRAM and the other GPU processes, for crash diagnosis.
    runner(args)->(rc, out) is injectable for tests. Never raises: a missing
    nvidia-smi is recorded as such, not invented."""
    def run(args):
        if runner is not None:
            rc, out = runner(args)
            return rc, str(out or "")
        r = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return r.returncode, r.stdout or ""
    snap = {"t": datetime.now().isoformat(timespec="seconds")}
    try:
        rc, out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,"
                       "utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"])
        parts = [x.strip() for x in (out.strip().splitlines() or [""])[0].split(",")]
        if rc == 0 and len(parts) >= 6:
            snap.update(gpu=parts[0], total_mb=int(float(parts[1])), used_mb=int(float(parts[2])),
                        free_mb=int(float(parts[3])), util_pct=int(float(parts[4])), temp_c=int(float(parts[5])))
        else:
            snap["error"] = f"nvidia-smi rc={rc}"
    except Exception as e:
        snap["error"] = f"{type(e).__name__}: {e}"[:160]
    try:
        rc, out = run(["nvidia-smi", "--query-compute-apps=pid,used_memory,name",
                       "--format=csv,noheader,nounits"])
        procs = []
        for line in (out or "").splitlines():
            bits = [x.strip() for x in line.split(",", 2)]
            if len(bits) == 3 and bits[0].isdigit():
                procs.append({"pid": int(bits[0]), "used_mb": int(float(bits[1])), "name": bits[2][:80]})
        snap["processes"] = procs
    except Exception as e:
        snap["processes_error"] = f"{type(e).__name__}: {e}"[:160]
    return snap


def parse_job_settings(command, tail=""):
    """i088: the settings a crash diagnosis needs -- batch size, precision,
    sequence/context length, learning rate, folds -- from the command and
    the log, only where they are actually stated."""
    text = f"{command or ''}\n{(tail or '')[:20000]}"
    out = {}
    pats = {"batch_size": r"(?i)--?batch(?:[_-]?size)?[= ]+(\d+)|\bbatch[_ ]?size\s*[:=]\s*(\d+)|\bbs\s*=\s*(\d+)",
            "seq_len": r"(?i)--?(?:seq[_-]?len|max[_-]?len|context|ctx)[= ]+(\d+)|\bseq[_ ]?len\s*[:=]\s*(\d+)",
            "lr": r"(?i)--?(?:lr|learning[_-]?rate)[= ]+([0-9.eE+-]+)|\blr\s*[:=]\s*([0-9.eE+-]+)",
            "grad_accum": r"(?i)--?grad(?:ient)?[_-]?accum(?:ulation)?(?:[_-]?steps)?[= ]+(\d+)",
            "epochs": r"(?i)--?epochs?[= ]+(\d+)|\bepochs?\s*[:=]\s*(\d+)",
            "folds": r"(?i)--?(?:folds?|n[_-]?splits?)[= ]+(\d+)|\b(\d+)[- ]fold\b"}
    for k, pat in pats.items():
        m = re.search(pat, text)
        if m:
            out[k] = next((x for x in m.groups() if x), "")
    m = re.search(r"(?i)\b(bf16|bfloat16|fp16|float16|fp32|float32|tf32|amp|mixed[_ ]precision)\b", text)
    if m:
        out["precision"] = m.group(1).lower()
    return out


def diagnose_gpu_crash(j, tail, snapshot=None):
    """i088: what is known about a GPU/OOM crash before anyone retries it:
    the error line, the settings, free VRAM and other GPU processes at
    start and at the crash, and honest likely causes (not a proven cause)."""
    tail = tail or ""
    err = next((x.strip()[:300] for x in reversed(tail.splitlines())
                if GPU_CRASH_RE.search(x) or OOM_RE.search(x)), "")
    kind = j.get("crash_kind") or ("oom" if OOM_RE.search(tail) else "gpu" if GPU_CRASH_RE.search(tail) else "exit")
    settings = {**(j.get("settings") or {}), **parse_job_settings(j.get("command", ""), tail)}
    at_start, at_crash = j.get("gpu_at_start") or {}, snapshot if snapshot is not None else gpu_snapshot()
    causes = []
    others = [x for x in (at_crash.get("processes") or []) if x.get("pid") != j.get("pid")]
    if kind == "oom":
        causes.append("the job asked for more VRAM than was free (batch/sequence/model too big, "
                      "or another process held memory)")
    if re.search(r"(?i)CUBLAS_STATUS_INTERNAL_ERROR", tail):
        causes.append("cuBLAS internal error: often a corrupted CUDA context after an earlier OOM, "
                      "VRAM fragmentation/contention, or a driver/library mismatch -- not proven by the log alone")
    if others:
        causes.append(f"{len(others)} other GPU process(es) held VRAM at the crash "
                      f"({', '.join(str(x.get('name')) + ' ' + str(x.get('used_mb')) + 'MB' for x in others[:3])})")
    if at_crash.get("free_mb") is not None and at_crash["free_mb"] < 1024:
        causes.append(f"only {at_crash['free_mb']} MB VRAM was free when checked after the crash")
    if settings.get("precision") in ("bf16", "bfloat16", "fp16", "float16", "amp"):
        causes.append(f"precision was {settings['precision']}; a short fp32 smoke run separates a "
                      "precision/kernel fault from a memory fault")
    if not causes:
        causes.append("no GPU-specific cause is visible in the log; treat it as unproven until a smoke run passes")
    return {"kind": kind, "error": err, "exit": j.get("exit"), "settings": settings,
            "gpu_at_start": at_start, "gpu_at_crash": at_crash, "likely_causes": causes,
            "smoke_before_retry": True, "t": datetime.now().isoformat(timespec="seconds")}


def diagnosis_text(d):
    if not d:
        return ""
    s, a, c = d.get("settings") or {}, d.get("gpu_at_start") or {}, d.get("gpu_at_crash") or {}
    bits = [f"GPU crash diagnosis (i088, cause not proven): {d.get('kind')} exit {d.get('exit')}"
            + (f" -- {d['error']}" if d.get("error") else "")]
    if s:
        bits.append("settings: " + ", ".join(f"{k}={v}" for k, v in s.items()))
    for label, snap in (("at start", a), ("at crash", c)):
        if snap.get("free_mb") is not None:
            bits.append(f"VRAM {label}: {snap['free_mb']} MB free of {snap.get('total_mb')} "
                        f"({len(snap.get('processes') or [])} GPU process(es))")
        elif snap.get("error"):
            bits.append(f"VRAM {label}: unknown ({snap['error']})")
    bits.append("likely: " + "; ".join(d.get("likely_causes") or []))
    bits.append("Run a short smoke test before any full rerun/retry.")
    return "\n".join(bits)


def record_crash_diagnosis(gid, jid, j, tail):
    """i088: diagnose a crashed GPU/OOM job once and save it on the job +
    journal, before any retry decision reads it. Returns the diagnosis."""
    if j.get("status") != "crashed" or j.get("crash_kind") not in ("gpu", "oom"):
        return (j.get("diagnosis") or None)
    with _lock:
        g = load(gid)
        saved = (g.get("jobs") or {}).get(jid) or {}
        if saved.get("diagnosis"):
            return saved["diagnosis"]
        d = diagnose_gpu_crash({**saved, **j}, tail)
        if jid in g.get("jobs", {}):
            g["jobs"][jid].update(status="crashed", crash_kind=d["kind"], exit=j.get("exit"),
                                  diagnosis=d, ended=g["jobs"][jid].get("ended")
                                  or datetime.now().isoformat(timespec="seconds"))
            save(g)
    journal(gid, f"- **job {jid} GPU crash diagnosis (i088)**\n" + diagnosis_text(d))
    return d


def job_state(g, jid):
    j = dict(g["jobs"].get(jid) or {})
    if not j:
        return None
    tail = _tail(j["log"], 20000)
    j = classify_job(j, tail)
    if j["status"] in ("finished", "crashed"):
        note_best(g["id"], jid, j, tail)
        if j["status"] == "crashed":  # i088: diagnosis is recorded before any retry/wake reads it
            d = record_crash_diagnosis(g["id"], jid, j, tail)
            if d:
                j["diagnosis"] = d
    return j, tail


def best_score(g):
    vals = [x.get("cv") for x in (g.get("cv_log") or [])] + [x.get("score") for x in (g.get("score_log") or [])]
    if (g.get("best") or {}).get("cv") is not None:
        vals.append(g["best"]["cv"])
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return max(vals) if vals else None


def update_score_stall(g):
    """i066/i089: count rounds since the best score (CV or held-out check
    score) last improved. On first sight the count is worked out from the
    saved score history (i089), so an already-stuck goal asks at once
    instead of getting ~10 more rounds; that migration round is not
    counted twice. Resume resets the window (and marks history counted)."""
    if not g.get("stall_history_counted"):
        n = refresh_stall_from_history(g, ref_round=int(g.get("round") or 0))
        if "rounds_no_better_score" not in g:
            g["rounds_no_better_score"] = n
        return int(g["rounds_no_better_score"])
    cur = best_score(g)
    seen = g.get("best_score_seen")
    if cur is not None and (seen is None or cur > seen + 1e-9):
        g["best_score_seen"], g["rounds_no_better_score"] = cur, 0
    else:
        g["rounds_no_better_score"] = int(g.get("rounds_no_better_score") or 0) + 1
    return g["rounds_no_better_score"]


def stall_limit(g):
    try:
        return int(g.get("stall_limit", 10))
    except (TypeError, ValueError):
        return 10


def score_entries(g):
    """Every recorded score with its round: CV rows and held-out check rows."""
    rows = [{"round": x.get("round"), "value": x.get("cv"), "kind": "cv",
             "job": x.get("job"), "method": x.get("method")} for x in (g.get("cv_log") or [])]
    rows += [{"round": x.get("round"), "value": x.get("score"), "kind": "heldout",
              "job": None, "method": x.get("check")} for x in (g.get("score_log") or [])]
    if (g.get("best") or {}).get("cv") is not None:
        rows.append({"round": g["best"].get("round"), "value": g["best"]["cv"], "kind": "cv",
                     "job": g["best"].get("job"), "method": None})
    return [r for r in rows if isinstance(r.get("value"), (int, float))]


def stall_from_history(g, ref_round=None):
    """i089: rounds since the best recorded score last improved, worked out
    from the saved score history -- a goal stuck since round 6 is counted
    from round 6, not from whenever this rule was adopted. ref_round is
    the last completed round. None when no score was ever recorded (a
    checks-only goal is not declared score-stuck from history alone)."""
    rows = score_entries(g)
    if not rows:
        return None
    if ref_round is None:
        hist = [h.get("round") for h in (g.get("history") or []) if isinstance(h.get("round"), int)]
        ref_round = max(hist) if hist else max(0, int(g.get("round") or 1) - 1)
    base = int(g.get("stall_baseline_round") or 0)
    best, last_improve = None, base
    for r in sorted(rows, key=lambda x: (x["round"] if isinstance(x.get("round"), int) else -1)):
        if best is None or r["value"] > best + 1e-9:
            best = r["value"]
            if isinstance(r.get("round"), int):
                last_improve = max(last_improve, r["round"])
    return max(0, int(ref_round) - last_improve)


def refresh_stall_from_history(g, ref_round=None):
    """i089 one-time migration for existing goals: fold the past stall into
    the counter once (resume marks it counted, so a resumed goal gets a
    fresh window instead of being re-stopped by its own history)."""
    if g.get("stall_history_counted"):
        return int(g.get("rounds_no_better_score") or 0)
    past = stall_from_history(g, ref_round)
    g["stall_history_counted"] = True
    if past is not None:
        g["rounds_no_better_score"] = max(int(g.get("rounds_no_better_score") or 0), past)
        g["best_score_seen"] = best_score(g)
    return int(g.get("rounds_no_better_score") or 0)


def job_gpu_hours(g):
    """GPU hours the goal's jobs used: started->ended where recorded, else
    the job log's mtime for a dead job (labelled an estimate by callers)."""
    total, estimated = 0.0, False
    for j in (g.get("jobs") or {}).values():
        try:
            start = datetime.fromisoformat(j["started"])
        except (KeyError, TypeError, ValueError):
            continue
        end = None
        for k in ("ended", "finished_at"):
            try:
                end = datetime.fromisoformat(j[k]); break
            except (KeyError, TypeError, ValueError):
                pass
        if end is None and j.get("status") in ("finished", "crashed") and j.get("log"):
            try:
                end = datetime.fromtimestamp(Path(j["log"]).stat().st_mtime); estimated = True
            except OSError:
                pass
        if end is None and j.get("status") == "running":
            end = datetime.now()
        if end and end > start:
            total += min((end - start).total_seconds(), 7 * 86400) / 3600
    return round(total, 2), estimated


def stuck_summary(g):
    """i090: the one-page summary shown when a goal is stuck: best CV and
    held-out, what was tried, which jobs crashed, GPU hours, and the
    choices. User-facing: held-out scores ARE shown here (only the worker
    is kept from them, i087)."""
    cvs = [x for x in (g.get("cv_log") or []) if isinstance(x.get("cv"), (int, float))]
    best_cv = max(cvs, key=lambda x: x["cv"]) if cvs else None
    if (g.get("best") or {}).get("cv") is not None and (not best_cv or g["best"]["cv"] > best_cv["cv"]):
        best_cv = {"cv": g["best"]["cv"], "round": g["best"].get("round"), "job": g["best"].get("job"),
                   "method": None}
    held = [x for x in (g.get("score_log") or []) if isinstance(x.get("score"), (int, float))]
    m = re.search(r"above\s+(0?\.\d+)", " ".join(c.get("text", "") for c in g.get("checks") or [])
                  + " " + str(g.get("goal") or ""), re.I)
    hours, estimated = job_gpu_hours(g)
    crashed = [{"job": jid, "kind": j.get("crash_kind") or "crash", "exit": j.get("exit"),
                "round": j.get("round"),
                "error": ((j.get("diagnosis") or {}).get("error") or "")[:200]}
               for jid, j in (g.get("jobs") or {}).items() if j.get("status") == "crashed"]
    return {"round": g.get("round"), "status": g.get("status"),
            "stall_rounds": int(g.get("rounds_no_better_score") or 0), "stall_limit": stall_limit(g),
            "best_cv": best_cv, "cv_count": len(cvs),
            "best_heldout": max((x["score"] for x in held), default=None),
            "last_heldout": held[-1]["score"] if held else None,
            "target": float(m.group(1)) if m else None,
            "tried": [{"r": x.get("r"), "what": str(x.get("what") or "")[:160],
                       "result": str(x.get("result") or "")[:120], "verdict": x.get("verdict")}
                      for x in (g.get("tried") or [])[-8:]],
            "crashed_jobs": crashed[-8:], "crashed_count": len(crashed),
            "gpu_hours": hours, "gpu_hours_estimated": estimated,
            "choices": [
                {"id": "new_approach", "label": "Try a new approach",
                 "detail": "Resume with a genuinely different method family, not another tweak."},
                {"id": "more_data", "label": "Get more / better data",
                 "detail": "Resume aimed at data first: more rows, cleaner labels, new features."},
                {"id": "different_target", "label": "Change the target",
                 "detail": "You edit the goal/checks (only you can); the worker is told the new target."}]}


def stuck_summary_text(g):
    s = stuck_summary(g)
    f4 = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "none recorded"
    lines = [f"## Stuck summary (i090) -- round {s['round']}, "
             f"{s['stall_rounds']} rounds with no better score (limit {s['stall_limit']})",
             f"- Best CV: {f4((s['best_cv'] or {}).get('cv'))}"
             + (f" (round {s['best_cv'].get('round')}, job {s['best_cv'].get('job')})" if s["best_cv"] else "")
             + f"; {s['cv_count']} CV score(s) recorded",
             f"- Best held-out: {f4(s['best_heldout'])}; last held-out: {f4(s['last_heldout'])}"
             + (f"; target above {s['target']}" if s["target"] else ""),
             f"- GPU hours used by jobs: {s['gpu_hours']}" + (" (estimated from job logs)" if s["gpu_hours_estimated"] else ""),
             f"- Crashed jobs: {s['crashed_count']}"
             + (": " + "; ".join(f"{c['job']} ({c['kind']}, exit {c['exit']})" for c in s["crashed_jobs"]) if s["crashed_jobs"] else ""),
             "- Recently tried:"]
    lines += [f"  - r{x['r']} [{x['verdict']}] {x['what']}" + (f" -> {x['result']}" if x["result"] else "")
              for x in s["tried"]] or ["  - (nothing recorded)"]
    lines.append("- Your choices: " + " · ".join(f"{c['label']} ({c['detail']})" for c in s["choices"])
                 + " · or Resume to continue the same approach, or Stop.")
    return "\n".join(lines)


def known_heldout(g):
    return [x.get("score") for x in (g.get("score_log") or []) if isinstance(x.get("score"), (int, float))]


def worker_text(g, text):
    """i058: what the worker may see (held-out hidden until the goal is done)."""
    if (g or {}).get("status") == "done":
        return str(text or "")
    g = g or {}
    return integrity.redact_heldout(text, known_heldout(g),
                                     cv_values=[x.get("cv") for x in (g.get("cv_log") or [])])


def redact_for_worker(gid, text):
    try:
        return worker_text(load(gid), text)
    except Exception:
        return integrity.redact_heldout(text)


def _method_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def open_experiment(g):
    """i067: the experiment that has a method card but no CV yet (explicit
    record, or derived for goals from before this rule)."""
    oe = g.get("open_experiment")
    if isinstance(oe, dict) and oe.get("method"):
        if len(g.get("cv_log") or []) > int(oe.get("cv_n") or 0):
            return None  # its CV landed
        return oe
    card = last_card(g["id"]) if g.get("id") else {}
    if card.get("method") and not any((x.get("round") or 0) >= (card.get("round") or 0)
                                      for x in (g.get("cv_log") or [])):
        # only derive when a job/card is recent enough to be the live experiment
        if (g.get("round") or 0) - (card.get("round") or 0) <= 3:
            return {"method": card["method"], "round": card.get("round"), "cv_n": len(g.get("cv_log") or []),
                    "derived": True}
    return None


SCORE_RE = re.compile(r"(?i)(?:held.?out|test|dev)[^\n]{0,40}?(?:balanced accuracy|accuracy|macro.?f1|f1|score|auc)\s*[:=]?\s*(\d?\.\d+)")


def record_scores(gid, res):
    """Score tracker (user, 2026-12-19: 'add a current score tracker'): the number each check prints, every time the app runs it."""
    rows = []
    for cid, (code, out) in res.items():
        m = SCORE_RE.findall(out or "")
        if m:
            rows.append({"t": datetime.now().isoformat(timespec="minutes"), "check": cid, "score": float(m[-1]), "pass": code == 0})
    if rows:
        with _lock:
            g = load(gid)
            for x in rows:
                x["round"] = g["round"]
            g["score_log"] = (g.get("score_log") or []) + rows
            g["score_log"] = g["score_log"][-200:]
            save(g)


def code_fingerprint(code, cmd):
    """Same model code (comments, blank lines and spacing ignored) and same command -> same fingerprint."""
    lines = [re.sub(r"\s+", " ", re.sub(r"(?<!['\"])#.*$", "", x)).strip() for x in code.splitlines()]
    run = re.findall(r"[\w\-]+\.py(?:\s+--?[\w\-]+(?:[ =][^\s\"';&|}]+)?)*", cmd)  # the script and its flags, however it is launched
    norm = "\n".join(x for x in lines if x) + "\n" + (" ".join(run) if run else re.sub(r"\s+", " ", cmd).strip()).lower()
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def next_operator(g):
    """AIDE-style search policy (Jiang et al. 2025, arXiv 2502.13138; Toledo et al., NeurIPS 2025, arXiv 2507.02554):
    every step is one operator on one node of the solution tree - DEBUG the last crashed run, DRAFT a new solution
    until there are 3 different ones, otherwise IMPROVE the best. A draft that scores below the best is not a dead end:
    it is a blend ingredient and gets improved later (user, 2026-12-20)."""
    jobs = [j for j in (g.get("jobs") or {}).values() if j.get("status") in ("finished", "crashed") and j.get("fp")]
    if jobs:
        last = max(jobs, key=lambda j: j.get("started", ""))
        tail = _tail(last.get("log") or "", 3000)
        m = re.search(r"exit code (\d*)\]", tail)
        if (last.get("status") == "crashed" or (m and m.group(1) != "0")) and last.get("cv") is None:
            err = [x for x in tail.splitlines() if re.search(r"Error|Exception|Traceback|not found|No such", x)][-2:]
            return ("DEBUG", f"the last run ({last.get('method') or 'job'}) crashed (exit code {m.group(1) or '?'}): {' | '.join(e.strip()[:160] for e in err)}. "
                    "Fix exactly that error in the same model and run it again; change nothing else.")
    cvs = g.get("cv_log") or []
    kinds = {re.sub(r"[^a-z]", "", (x.get("method") or "").lower())[:24] for x in cvs}
    best = g.get("best") or {}
    if len(kinds) < 3:
        return ("DRAFT", f"only {len(kinds)} different solution(s) have a CV. Write a NEW solution of a different family (a goal_templates "
                "file not yet measured: lora_names, atlas_lm, hidden_probe, encoder_finetune with other settings) and get its 5-fold CV. "
                "It may score below the best: a draft is kept for the blend.")
    weaker = [x for x in cvs if best and x.get("cv") is not None and x["cv"] < best.get("cv", 0) and x.get("job") != best.get("job")]
    _src = (f"the best model file ({best.get('file')}, CV {best.get('cv', 0):.4f})" if best.get("file")
            else f"the best recorded CV {best.get('cv', 0):.4f} (job {best.get('job', '?')}; no model file was kept, i086 -- rebuild that job's method first)")
    return ("IMPROVE", f"start from {_src} and make ONE change: "
            "a setting, more data, or blending in a weaker draft with different errors"
            + (f" (drafts available: {', '.join(sorted({x['method'][:50] for x in weaker})[:4])})" if weaker else "") + ".")


def pre_state(g):
    """Fingerprint of everything the pre-check's output depends on: the model file, every goal template, and the
    predictions file it wrote. None if something is missing."""
    try:
        folder = Path(guard.project_folder(g["project"]) or ".")
        mf = folder / (g.get("model_file") or "")
        parts = [mf.read_bytes()] if g.get("model_file") else []
        tdir = mf.parent / "goal_templates"
        parts += [f.read_bytes() for f in sorted(tdir.glob("*.py"))] if tdir.is_dir() else []
        preds = mf.parent.parent / "out" / "goal_heldout_preds.csv"  # <project>/src/goal_model.py -> <project>/out/
        if not preds.is_file():
            return None
        parts += [preds.read_bytes()]
        return hashlib.sha1(b"\0".join(parts)).hexdigest()[:16]
    except OSError:
        return None


def auto_cv(g):
    """The mechanical step no worker should be able to skip: when the model file has no 5-fold CV yet for its exact code,
    the app starts that CV job itself (overnight 2026-12-20, smaller workers changed the model and never ran the CV).
    The CV command is the pre-check without --final. Returns the tool's answer, or '' when nothing was started."""
    pre = (g.get("pre_check") or "").strip()
    if "--final" not in pre or not g.get("model_file") or live_jobs(g["id"]):
        return ""
    cmd = pre.replace(" --final", "")
    mf = Path(guard.project_folder(g["project"]) or ".", g["model_file"])
    if not mf.is_file():
        return ""
    fp = code_fingerprint(mf.read_text(encoding="utf-8", errors="replace"), quote_exe(env_python(cmd, g.get("env"))))
    if any(j.get("fp") == fp for j in (g.get("jobs") or {}).values()):
        return ""
    out = run_tool("start_job", {"command": cmd, "name": f"auto_cv_r{g['round']}"}, {"_goal": g["id"]})
    journal(g["id"], f"- the app started the 5-fold CV of the changed model itself: {out[:200]}")
    return out


def model_label(path):
    """What a job ran, from the first line of its model file's docstring (the last design card can be older than the code)."""
    try:
        m = re.match(r'\s*(?:"""|\'\'\')\s*(.+)', Path(path).read_text(encoding="utf-8", errors="replace"))
        return re.sub(r"^.*?goal model:\s*", "", m.group(1)).strip().rstrip(".")[:120] if m else ""
    except OSError:
        return ""


def critic_for(g):
    """The critic for this round. When the loop is stuck (2+ rounds without gain) and a stuck_critic is set, that model
    takes the critic's seat: a different family looks at the loop with fresh eyes (user, 2026-12-20: Hermes as the critic
    when there is a stuck loop)."""
    if g.get("stuck_critic") and g.get("no_gain", g.get("no_progress", 0)) >= 2:
        return g["stuck_critic"]
    return g["critic_model"]


def last_card(gid):
    try:
        with open(gdir(gid) / "method_cards.jsonl", encoding="utf-8") as f:
            return json.loads(f.readlines()[-1])
    except (OSError, IndexError, ValueError):
        return {}


NO_CV_ROUNDS = 3


def card_blocked(gid, method=""):
    """Designing without measuring is going in circles (rounds 59-76 of an earlier goal: 18 rounds of new cards, no CV).
    i067: finish one experiment before another -- a NEW method card is refused while the previous
    experiment has no CV recorded (same method = continuing it, allowed; a crashed job closes it)."""
    with _lock:
        g = load(gid)
        if "last_cv_round" not in g and "cv_rounds_from" not in g:  # count from the first card after this rule began
            g["cv_rounds_from"] = g["round"]
            save(g)
    oe = open_experiment(g)
    if oe and method and _method_key(method) != _method_key(oe.get("method")):
        return (f"Refused (i067): finish the current experiment first: '{oe.get('method')}' (card round "
                f"{oe.get('round')}) has no CV yet. Run its 5-fold CV (smoke_test, then start_job + wait_job) "
                "or let its job crash/finish, then card a new method. One experiment at a time, each with its CV score.")
    since = g["round"] - g.get("last_cv_round", g["cv_rounds_from"] if "cv_rounds_from" in g else g["round"])
    if since >= NO_CV_ROUNDS:
        return (f"Refused: {since} rounds without a new CV number. Before any new design, measure the CURRENT model: fix it if it is "
                "broken, smoke_test, then the 5-fold CV with start_job and wait_job. A new card is accepted once a CV is recorded.")
    return ""

LADDER_MARGIN = 0.005  # about the CV's standard error (5 folds, per-fold SD ~0.015); smaller gains are noise


def ladder_line(g):
    lad = g.get("ladder") or {}
    bar = lad.get("bar") if lad.get("bar") is not None else (g.get("best") or {}).get("cv")
    return (f"WIN CONDITION (ladder; user, 2026-12-20): a 5-fold CV of at least {bar + LADDER_MARGIN:.4f} (bar {bar:.4f} + {LADDER_MARGIN}) "
            f"is a WIN and raises the bar ({len(lad.get('wins', []))} wins so far). Final target: held-out above 0.90 (check C1). "
            "Aim for BIG jumps (+0.01 or more): add strong new members (fine-tuned readers, sibling specialists) and stack "
            "out-of-fold predictions; one-setting tweaks rarely clear the bar.") if bar is not None else ""


CV_RE = re.compile(r"(?i)(?:5[- ]?fold\s+cv|cv|oof|out[- ]of[- ]fold|cross[- ]?validation)"
                   r"[^\n]{0,40}?(?:balanced accuracy|accuracy|macro[- ]?f1|f1|score|auc)\s*[:=]?\s*(\d?\.\d+)")


def extract_cv(tail):
    """i086: the CV score a job log reports, or None. Held-out/test lines are
    never read as CV (provenance, i087); the last CV line wins."""
    found = []
    for line in (tail or "").splitlines():
        if re.search(r"(?i)held[- ]?out|test set|dev set", line):
            continue
        found += CV_RE.findall(line)
    return float(found[-1]) if found else None


def note_best(gid, jid, j, tail):
    """Keep wins (user, 2026-12-19) and record every CV (i086): a finished
    job whose log reports a CV is recorded in cv_log whether or not a model
    snapshot exists -- most jobs (training, encoders, blends) have no model
    file, and skipping them left 0 recorded CVs after 43 rounds, starving
    the stall detector (i066/i089) and the one-experiment rule (i067).
    Only keeping the best model FILE needs the snapshot."""
    cv = extract_cv(tail)
    if cv is None and j.get("log"):
        cv = extract_cv(_tail(j["log"], 500000))  # the CV line may be far above the tail
    if cv is None:
        return
    snap = j.get("model_snap") or ""
    have_snap = bool(snap) and Path(snap).is_file()
    with _lock:
        g = load(gid)
        if jid in g.setdefault("cv_seen", []):
            return
        g["cv_seen"].append(jid)
        if jid in g.get("jobs", {}):
            g["jobs"][jid]["cv"] = cv
            g["jobs"][jid].setdefault("ended", datetime.now().isoformat(timespec="seconds"))
        g.setdefault("cv_log", []).append({"round": j.get("round", g["round"]), "job": jid, "cv": cv,
                                           "method": j.get("method") or f"job {jid}",
                                           "model_file": bool(have_snap)})
        g["cv_log"] = g["cv_log"][-200:]
        g["last_cv_round"] = g["round"]
        g.pop("open_experiment", None)  # i067: this experiment now has its CV; the next may start
        best = g.get("best") or {}
        # ladder (user, 2026-12-20: "keep beating the previous until you reach 0.9"): a CV at least LADDER_MARGIN above the
        # last win is a WIN and raises the bar; smaller gains still update the kept best but are not counted as wins
        lad = g.setdefault("ladder", {"bar": best.get("cv"), "wins": []})
        if lad.get("bar") is None or cv >= lad["bar"] + LADDER_MARGIN:
            lad["wins"].append({"round": g["round"], "job": jid, "cv": cv, "previous_bar": lad.get("bar"), "method": j.get("method") or ""})
            journal(gid, f"## WIN {len(lad['wins'])} (ladder): 5-fold CV {cv:.4f} beats the bar {lad.get('bar')} by >= {LADDER_MARGIN}; new bar {cv:.4f}")
            lad["bar"] = cv
        if cv > best.get("cv", -1):
            if have_snap:
                bd = gdir(gid) / "best"
                bd.mkdir(exist_ok=True)
                f = bd / f"model_cv{cv:.4f}_{jid}.py"
                shutil.copy2(snap, f)
                g["best"] = {"cv": cv, "job": jid, "round": g["round"], "file": str(f), "previous": best.get("cv")}
                journal(gid, f"## NEW BEST: 5-fold CV {cv:.4f} (was {best.get('cv', 'none')}), job {jid}; its model file is kept at `{f}`")
            else:
                # i086: the score counts even though no model file can be kept;
                # never point "best file" at a different model's code.
                g["best"] = {"cv": cv, "job": jid, "round": g["round"], "file": "",
                             "previous": best.get("cv"), "no_model_file": True,
                             "previous_file": best.get("file") or ""}
                journal(gid, f"## NEW BEST CV {cv:.4f} (was {best.get('cv', 'none')}), job {jid} -- recorded "
                             "without a model file (i086); rebuild it from that job's command/method")
        else:
            journal(gid, f"- CV recorded (i086): job {jid} CV {cv:.4f}"
                         + ("" if have_snap else " (no model file; score still counts)"))
        save(g)

# ------------------------------------------------------------------ i030 GPU training handoff
# The goal worker may pause/unload itself so a smaller overseer model can start training.
# start_job+wait_job already unloaded the worker, but only AFTER the job had started (training could OOM beside
# Glimmer, and rounds 16-24 wasted themselves on wrong-interpreter smoke runs). request_gpu_training is atomic:
# preflight the exact interpreter -> checkpoint -> unload worker -> verify VRAM -> small overseer starts/monitors
# the job -> worker resumes with the result, even on crash (state persisted in goal.json gpu_handoff).
DESTRUCTIVE = re.compile(r"(?i)\b(remove-item|rm\s+-rf|del\s+/[sq]|format\s|git\s+(push|reset\s+--hard|clean)|shutdown|stop-computer|taskkill|stop-process)\b")

def training_command_error(cmd):
    """Refuse destructive / held-out / submission commands before anything is unloaded or started."""
    if not str(cmd or "").strip():
        return "Refused: empty training command."
    if DESTRUCTIVE.search(cmd):
        return "Refused: destructive command; a GPU handoff never deletes, pushes, resets or kills processes."
    if re.search(r"goal_system\.py\b[^;|&]*--final", cmd):
        return "Refused: the app runs `--final` itself; train/CV only, held-out is judged by the checks."
    if re.search(r"(?i)\bkaggle\s+competitions\s+submit\b", cmd):
        return "Refused: no competition submission without your explicit go-ahead."
    return ""

def gpu_room_ok(free_mb, expected_mb):
    """i081: (ok, why) for starting/resuming training with expected VRAM."""
    if not expected_mb:
        return True, "no expected VRAM given; starting after unload (overseer watches for OOM)"
    if free_mb is None:
        return False, f"Refused before starting training: VRAM free could not be verified and {expected_mb} MB is needed; not starting blind."
    if free_mb < expected_mb:
        return False, (f"Refused before starting training: {free_mb} MB VRAM free after unloading the worker, "
                       f"but training needs about {expected_mb} MB. Free the GPU or lower batch/context, then retry.")
    return True, f"VRAM check OK: {free_mb} MB free >= {expected_mb} MB needed"


def find_checkpoint(folder, command=""):
    """i081: a checkpoint the retry can resume from (named in the command, or
    a ckpt/checkpoint file in the project, shallow search). '' if none."""
    if re.search(r"(?i)ckpt|checkpoint|resume", command or ""):
        return "named in the training command"
    root = Path(folder or ".")
    pats = ("ckpt.pt", "checkpoint*.pt", "ckpt*.pt", "out/ckpt.pt", "out/checkpoint*.pt",
            "models/ckpt.pt", "checkpoints/*.pt")
    found = []
    for pat in pats:
        try:
            found += [p for p in root.glob(pat) if p.is_file()]
        except OSError:
            pass
    if not found:
        return ""
    return str(max(found, key=lambda p: p.stat().st_mtime))


def oom_retry_ok(status, crash_kind, retry_count, checkpoint):
    """i081: retry ONCE from a checkpoint after an OOM crash, never in a loop."""
    return status == "crashed" and crash_kind == "oom" and int(retry_count or 0) < 1 and bool(checkpoint)


def python_exe_from_command(cmd, project=""):
    """The exact interpreter a command names (quoted paths with spaces included), else ''."""
    m = re.search(r'"([^"]*python(?:\.exe)?)"', cmd) or re.search(r"'([^']*python(?:\.exe)?)'", cmd) \
        or re.search(r"((?:[\w.\-]+[\\/])+[\w.\-]*python(?:\.exe)?)", cmd)
    if not m:
        return ""
    exe = m.group(1)
    if project and not os.path.isabs(exe):
        exe = str(Path(project) / exe)
    return exe

def preflight_training(cmd, project="", imports=("numpy",), runner=None):
    """Fail fast (critic r20/r22): the documented interpreter must exist and import before the worker unloads.
    Returns (ok, message). runner(exe, code)->(rc, out) is injectable for tests."""
    exe = python_exe_from_command(cmd, project)
    if not exe:
        return True, "preflight: no explicit python interpreter in command; relying on the goal environment"
    if not Path(exe).exists():
        return False, f"Refused before unloading: interpreter not found: {exe}. Use the exact quoted path from the script docstring."
    mods = [m for m in (imports or []) if re.fullmatch(r"[\w.]+", str(m))]
    if not mods:
        return True, f"preflight: interpreter exists: {exe}"
    code = "; ".join(f"import {m}" for m in mods) + "; print('PREFLIGHT OK')"
    if runner is None:
        def runner(e, c):
            r = subprocess.run([e, "-c", c], capture_output=True, text=True, timeout=180,
                               cwd=project or None, creationflags=CREATE_NO_WINDOW)
            return r.returncode, (r.stdout or "") + (r.stderr or "")
    try:
        rc, out = runner(exe, code)
    except Exception as e:
        return False, f"Refused before unloading: preflight of {exe} failed to run: {type(e).__name__}: {e}"
    if rc != 0 or "PREFLIGHT OK" not in out:
        tail = " | ".join(out.strip().splitlines()[-3:])
        return False, f"Refused before unloading: {exe} cannot import {', '.join(mods)} (exit {rc}): {tail}"
    return True, f"preflight OK: {exe} imports {', '.join(mods)}"

def empty_report_error(report, tool_calls, diffs):
    """Critic r23: a round with no tool calls and no code change is a plan, not evidence; block its submission
    as progress (the critic already flags it; this names it in the journal deterministically)."""
    if not tool_calls and not diffs:
        return "empty round: 0 tool calls and 0 code changes; a plan/mock output is not evidence"
    return ""

TOOLS = [
    {"type": "function", "function": {"name": "method_card", "description": "REQUIRED before you change the goal's model file. Write the design of ONE method, from a paper or a knowledge-tree node (PaperCoder-style plan + logic design). The app stores it and adds it to the knowledge tree.",
     "parameters": {"type": "object", "properties": {
        "method": {"type": "string", "description": "name of the method"},
        "papers": {"type": "array", "items": {"type": "string"}, "description": "paper ids it comes from (arXiv/DOI), or the tree node"},
        "why_new": {"type": "string", "description": "why this is a NEW direction, not another variant of something already tried"},
        "inputs": {"type": "string", "description": "what goes in (texts, extra data, which local model)"},
        "steps": {"type": "array", "items": {"type": "string"}, "description": "the algorithm, in execution order, one step each"},
        "hyperparams": {"type": "object", "description": "every setting with its value; take values from the paper, never invent"},
        "runtime": {"type": "string", "description": "CPU or GPU, expected minutes per CV fold"},
        "expected_cv": {"type": "number", "description": "the 5-fold CV you expect"},
        "unclear": {"type": "array", "items": {"type": "string"}, "description": "what the paper does not say and how you resolve it"}},
        "required": ["method", "papers", "steps", "hyperparams", "expected_cv"]}}},
    {"type": "function", "function": {"name": "smoke_test", "description": "Run the goal's quick smoke test of the model file (a few hundred texts, minutes). REQUIRED to pass after you change the model file, before any full run or start_job.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "start_job", "description": "Start a long or GPU-heavy command (training, a big evaluation, a download) in the background, in the project folder; output goes to a log. Use it for anything over ~5 minutes or that needs the GPU (your own model fills the GPU), then call wait_job.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "PowerShell command, e.g. python train.py --epochs 1"}, "name": {"type": "string", "description": "short name, letters/digits"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "job_status", "description": "Is a background job still running? Its state, exit code if finished, and the end of its log.",
     "parameters": {"type": "object", "properties": {"job": {"type": "string"}}, "required": ["job"]}}},
    {"type": "function", "function": {"name": "request_gpu_training", "description": "Train a LARGER model that needs the GPU: pause yourself atomically. The app preflights the exact interpreter (imports), checkpoints the goal, unloads your model and verifies VRAM is freed, then the small overseer model (CPU) starts and monitors the training job; you resume automatically with its exit code and log tail, even if it crashes. Use this instead of start_job+wait_job for GPU training (reader/encoder/LoRA). Command runs in the project folder; no destructive commands, no --final, no submission.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "training command with the exact quoted interpreter path, e.g. & \"C:\\...\\.venv-train\\Scripts\\python.exe\" src/train_reader.py"}, "name": {"type": "string", "description": "short job name"}, "reason": {"type": "string", "description": "why this training, what it should prove, keep/drop rule fixed before the run"}, "expected_vram_mb": {"type": "integer", "description": "VRAM the training needs, MB"}, "timeout_minutes": {"type": "integer", "description": "max wait before the overseer wakes you (default 240)"}, "imports": {"type": "array", "items": {"type": "string"}, "description": "modules the interpreter must import in preflight (default [numpy])"}}, "required": ["command", "reason"]}}},
    {"type": "function", "function": {"name": "wait_job", "description": "End this round and wait until the job finishes or max_minutes pass. Your model is unloaded so the job has the GPU; a small model watches the log. The next round gets the log.",
     "parameters": {"type": "object", "properties": {"job": {"type": "string"}, "max_minutes": {"type": "integer"}}, "required": ["job"]}}},
    {"type": "function", "function": {"name": "delete_file", "description": "Delete a file or folder inside the project. It is moved to this goal's trash (the user can restore it), never erased. Protected files cannot be deleted.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "project-relative path"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "stop_job", "description": "Stop one of this goal's background jobs.",
     "parameters": {"type": "object", "properties": {"job": {"type": "string"}}, "required": ["job"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def run_tool(name, a, opts, needs_ok=None):
    gid = opts.get("_goal")
    if not gid:
        return "Job tools work only inside a goal run."
    with _lock:
        g = load(gid)
    if name == "delete_file":
        root = Path(guard.project_folder(g["project"])).resolve()
        p = (root / a["path"]).resolve()
        if p == root or root not in p.parents:
            return "Refused: only files inside the project can be deleted."
        if not p.exists():
            return f"Not found: {a['path']}"
        if is_protected(gid, p) or any(x in p.parts for x in (".git",)):
            return "Refused: that file is protected (locked by the user) or part of git."
        dest = gdir(gid) / "trash" / datetime.now().strftime("%H%M%S") / p.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))
        journal(gid, f"- **deleted** `{p.relative_to(root)}` (in the goal's trash: {dest})")
        return f"Moved {p.relative_to(root)} to the goal's trash ({dest}); the user can restore it."
    if name == "request_gpu_training":
        cmd, reason = a.get("command", ""), str(a.get("reason") or "").strip()
        err = training_command_error(cmd)
        if err:
            return err
        if not reason:
            return "Refused: give a reason with the keep/drop rule fixed before the run."
        ok, why = guard.command_ok(cmd)
        if not ok:
            return "Refused: " + why
        if needs_ok and needs_ok(dict(opts, approval="auto"), "command", cmd):
            return "Refused: the command deletes, pushes, resets or forces, or names a path outside the project; goal runs never do that."
        busy = [k for k in live_jobs(gid)]
        if busy:
            return f"Refused: job {busy[0]} is still running; one GPU job at a time."
        project = guard.project_folder(g["project"]) or ""
        ok, msg = preflight_training(cmd, project, ["numpy"] if a.get("imports") is None else a["imports"])
        if not ok:
            journal(gid, f"- **GPU handoff refused at preflight**: {msg}")
            return msg
        # checkpoint + persist handoff BEFORE unloading, so a bridge restart recovers into wait/resume
        with _lock:
            g = load(gid)
            g["gpu_handoff"] = {"state": "paused_for_training", "reason": reason[:1000], "command": cmd,
                                "expected_vram_mb": int(a.get("expected_vram_mb") or 0),
                                "worker_model": g["model"], "overseer_model": g.get("overseer_model") or "rules only",
                                "requested": datetime.now().isoformat(timespec="seconds"), "preflight": msg,
                                "timeout_minutes": int(a.get("timeout_minutes") or 240)}
            save(g)
        journal(gid, f"- **GPU handoff (i030)**: {g['model']} pauses itself to train a larger model. Reason: {reason[:400]} "
                     f"({msg}; overseer {g.get('overseer_model') or 'rules only'} on CPU starts/monitors the job)")
        if APP is not None:  # unload BEFORE the job starts: training never OOMs beside the worker
            try:
                APP.unload_all()
            except Exception as e:
                journal(gid, f"- GPU handoff: unload failed ({type(e).__name__}); starting anyway, overseer watches for OOM")
            free = None
            try:
                free = int(APP.free_gpu_mb())
            except Exception:
                pass
            with _lock:
                g = load(gid)
                g["gpu_handoff"]["vram_free_mb_after_unload"] = free
                save(g)
            journal(gid, f"- GPU handoff: worker unloaded, VRAM free {free} MB" if free is not None else "- GPU handoff: worker unload requested (VRAM unverified)")
            expected = int(a.get("expected_vram_mb") or 0)
            if expected and free is not None and free < expected:
                time.sleep(5)  # VRAM release can lag the unload; recheck once before refusing
                try:
                    free = int(APP.free_gpu_mb())
                except Exception:
                    pass
            ok_gpu, why_gpu = gpu_room_ok(free, expected)
            if not ok_gpu:
                with _lock:
                    g = load(gid)
                    g.get("gpu_handoff", {}).update(state="blocked_gpu", error=why_gpu, vram_free_mb_after_unload=free)
                    save(g)
                journal(gid, f"- **GPU handoff blocked (i081)**: {why_gpu}")
                return why_gpu + " (worker was unloaded and will reload on your next step)"
        out = run_tool("start_job", {"command": cmd, "name": a.get("name") or "gpu_train"}, opts, needs_ok)
        if out.startswith("Refused") or " started " not in out:
            with _lock:
                g = load(gid)
                g.get("gpu_handoff", {}).update(state="failed_to_start", error=out[:500])
                save(g)
            return out + " (worker was unloaded for the handoff and will reload on your next step)"
        jid = out.split()[1]
        with _lock:
            g = load(gid)
            g["gpu_handoff"].update(job=jid, state="training")
            g["waiting"] = {"job": jid, "until": (datetime.now() + timedelta(minutes=int(a.get("timeout_minutes") or 240))).isoformat(timespec="seconds"),
                            "handoff": True}
            save(g)
        raise Halt("wait_job")  # round ends cleanly; wait() oversees, then after_round resumes the worker
    if name == "start_job":
        cmd = a["command"]
        ok, why = guard.command_ok(cmd)
        if not ok:
            return "Refused: " + why
        if needs_ok and needs_ok(dict(opts, approval="auto"), "command", cmd):
            return "Refused: the command deletes, pushes, resets or forces, or names a path outside the project; goal runs never do that."
        jid = re.sub(r"\W+", "", a.get("name") or "")[:24] or f"job{len(g['jobs']) + 1}"
        if jid in g["jobs"]:
            jid += str(len(g["jobs"]) + 1)
        jd = gdir(gid) / "jobs"
        jd.mkdir(exist_ok=True)
        ps1, log = jd / f"{jid}{plat.script_suffix()}", jd / f"{jid}.log"
        cmd = quote_exe(env_python(re.sub(r"\s*&&\s*", "; ", cmd) if plat.IS_WIN else cmd, g.get("env")))  # Windows PowerShell 5.1 has no &&
        ps1.write_text(plat.job_script(cmd), encoding="utf-8-sig" if plat.IS_WIN else "utf-8")
        snap, fp = "", ""
        mf = Path(guard.project_folder(g["project"]) or ".", g.get("model_file") or "")
        bad = model_name_error(cmd + "\n" + (mf.read_text(encoding="utf-8", errors="replace") if g.get("model_file") and mf.is_file() else ""),
                               guard.project_folder(g["project"]))
        if bad:  # every refusal comes BEFORE the process starts
            return bad
        if re.search(r"goal_system\.py\b[^;|&]*--final", cmd):  # held-out runs are the app's job, after every model change
            return ("Refused: the app runs `--final` itself (the pre-check) whenever the model changes, and the held-out score is in "
                    "the check output. Choose with the 5-fold CV: start_job without --final.")
        busy = [k for k in live_jobs(gid)]
        if busy:  # one GPU job at a time
            return f"Refused: job {busy[0]} is still running. Call wait_job on it first; two jobs at once fight over the GPU."
        if g.get("model_file") and mf.is_file():  # the exact model this job runs, so a new best CV can be kept
            fp = code_fingerprint(mf.read_text(encoding="utf-8", errors="replace"), cmd)
            twin = next((k for k, v in g["jobs"].items() if v.get("fp") == fp and (v.get("cv") is not None or "exit code 0]" in _tail(v.get("log") or "", 400))), None)
            if twin:  # user (2026-12-19): "ensure that it's not running in circles doing the same things"
                got = f"5-fold CV {g['jobs'][twin]['cv']:.4f}" if g["jobs"][twin].get("cv") is not None else "it finished; read its log with job_status"
                return (f"Refused: this exact model code with this command already ran as job {twin} ({got}, "
                        f"round {g['jobs'][twin].get('round', '?')}). Running it again gives the same result: change the model first.")
        _gpu_start = gpu_snapshot()  # i088: VRAM + other GPU processes at job start, for crash diagnosis
        p = subprocess.Popen(plat.script_argv(ps1), cwd=guard.project_folder(g["project"]),
                             env=workbench.env_vars(workbench.env_for(f"goal-{gid}", guard.project_folder(g["project"]))),
                             stdout=open(log, "wb"), stderr=subprocess.STDOUT, **plat.popen_group_kwargs())
        if g.get("model_file") and mf.is_file():
            snap = str(jd / f"{jid}_model.py")
            shutil.copy2(mf, snap)
        with _lock:
            g = load(gid)
            g["jobs"][jid] = {"command": cmd, "pid": p.pid, "log": str(log), "started": datetime.now().isoformat(timespec="seconds"), "status": "running", "model_snap": snap, "fp": fp, "round": g["round"],
                              "gpu_at_start": _gpu_start, "settings": parse_job_settings(cmd),
                              "method": model_label(snap) or str(last_card(gid).get("method") or "")[:120]}
            save(g)
        journal(gid, f"- job **{jid}** started: `{cmd}` (pid {p.pid})")
        return f"Job {jid} started (pid {p.pid}); log: {log}. Call wait_job to pause until it ends, or job_status to peek."
    jid = a.get("job", "")
    st = job_state(g, jid)
    if not st:
        return f"No job {jid}. Jobs: {', '.join(g['jobs']) or 'none'}"
    j, tail = st
    if name == "job_status":
        return (f"{jid}: {j['status']}" + (f" ({j.get('crash_kind')})" if j["status"] == "crashed" else "")
                + (f", exit code {j.get('exit')}" if j["status"] in ("finished", "crashed") else "")
                + (f"\n{diagnosis_text(j['diagnosis'])}" if j.get("diagnosis") else "")
                + f"\nlog end:\n{tail}")
    if name == "stop_job":
        plat.kill_tree(j["pid"])
        return f"{jid} stopped."
    if name == "wait_job":
        if j["status"] in ("finished", "crashed"):
            return f"{jid} already {j['status']} (exit code {j.get('exit')}).\nlog end:\n{tail}"
        with _lock:
            g = load(gid)
            g["waiting"] = {"job": jid, "until": (datetime.now() + timedelta(minutes=int(a.get("max_minutes") or 240))).isoformat(timespec="seconds")}
            save(g)
        raise Halt("wait_job")
    return "unknown job tool"


# ------------------------------------------------------------------ helpers
def _norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _json_from(text):
    """The JSON object in a reply (models sometimes add prose or ```json fences)."""
    text = text or ""
    try:
        return json.loads(text)
    except ValueError:
        pass
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(text[a:b + 1])
        except ValueError:
            return None
    return None


SCAM = [  # patterns in ADDED code lines that often mean a result is faked rather than earned
    (r"(?i)\b(acc|accuracy|f1|score|auc|precision|recall|bleu|rouge|j)\w*['\"]?\s*[:=]\s*0?\.\d{2,}", "a metric set to a literal number"),
    (r"(?i)print\(.*\b(pass(ed)?|success|accuracy|score)\b.*\d", "printing a success word or a score with a fixed number"),
    (r"(?i)except(\s+\w+)?(\s+as\s+\w+)?\s*:\s*(pass|continue)\b", "an error caught and ignored"),
    (r"(?i)@pytest\.mark\.skip|unittest\.skip|assert\s+true\b|pytest\.skip\(", "a skipped or always-true test"),
    (r"(?i)(test|dev|valid)\w*\.(csv|jsonl?|parquet|tsv)", "a test/dev/validation data file named in code (fine if it is only PREDICTED on after training; leakage if it is used to train, tune or choose)"),
    (r"(?i)(random_state|seed)\s*=\s*\d+", "a seed set or changed"),
]


def scam_scan(diffs):
    found = []
    for d in diffs:
        for line in d.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                for pat, what in SCAM:
                    if re.search(pat, line):
                        found.append(f"{what}: {line[1:].strip()[:160]}")
    return found[:20]


def keep_awake(on):
    """While a goal runs, Windows may not sleep (the run stops if the PC sleeps)."""
    plat.keep_awake(on)


RUNNER_LOCK = GOALS / "runner.lock"  # one goal runner across processes: pid, refreshed every 60 s


def runner_owner():
    """The pid holding the runner lock if its heartbeat is fresh (under 3 min), else None."""
    try:
        if time.time() - RUNNER_LOCK.stat().st_mtime < 180:
            return int(RUNNER_LOCK.read_text().strip() or 0) or None
    except (OSError, ValueError):
        pass
    return None


def own_runner():
    """Take or keep the lock; False if another live process holds it."""
    other = runner_owner()
    if other and other != os.getpid() and _alive(other):  # a lock left by an exited copy does not count
        return False
    RUNNER_LOCK.write_text(str(os.getpid()))
    return True


class Runner:
    """Runs one goal at a time (one GPU) and resumes active goals after a restart."""

    def __init__(self, app):
        global APP
        APP = app
        self.app = app
        self.current = None
        threading.Thread(target=self.heartbeat, daemon=True).start()
        threading.Thread(target=self.loop, daemon=True).start()

    def heartbeat(self):
        while True:
            if runner_owner() == os.getpid():
                os.utime(RUNNER_LOCK)
            time.sleep(60)

    # -------- JSON replies outside chat(), at the loaded context (no reload); cpu=True keeps the GPU free
    def ask_json(self, model, prompt, max_tokens=1500, cpu=False, system=None, ctx_cap=32768, ctx_force=0):
        a = self.app
        if cpu:
            ctx = 4096
        else:
            loaded = [m for m in a.get("/api/ps")["models"] if m["name"] == model]
            want = ctx_force or min(ctx_cap, a.max_fit_ctx(model))  # ctx_force: more context than fits the GPU (rest runs on the CPU)
            want = max(recovery.CTX_FLOOR, int(want * getattr(self, "scale", 1.0)))  # smaller after context/memory errors
            ctx = loaded[0].get("context_length") if loaded and loaded[0].get("context_length", 0) >= want else want
            if loaded and ctx != loaded[0].get("context_length"):
                loaded = []
            if not loaded:
                a.unload_all()
        est = getattr(a, "text_tokens", lambda s: len(s) / 3.2)
        prompt = recovery.fit_prompt(prompt, int((ctx - max_tokens - est(system or "") - 300) * 0.9), est)  # i029 safety margin
        msgs = ([{"role": "system", "content": integrity.pin_rules(system)}] if system else []) + [{"role": "user", "content": prompt}]  # i060
        req = {"model": model, "messages": msgs, "stream": False, "format": "json",
               "keep_alive": os.environ.get("BRIDGE_KEEP_ALIVE", "2h"), "think": "low" if str(model).partition(":")[0].lower() == "muse-glimmer-1.5" else False,
               "options": {"num_ctx": ctx, "num_predict": max_tokens, "temperature": 0.2, **({"num_gpu": 0} if cpu else {})}}
        if model in getattr(a, "NO_THINK", set()):
            req.pop("think")
        for _ in range(2):
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request(a.OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                             {"Content-Type": "application/json"}), timeout=1800).read())
                if hasattr(a, "note_usage"):
                    a.note_usage(r, ctx)
                return _json_from(r["message"]["content"]) or {}
            except urllib.error.HTTPError as e:
                if "think" in e.read().decode("utf-8", "replace").lower() and "think" in req:
                    req.pop("think")
                    continue
                raise
        return {}

    # -------- the round's critique: one critic (default), or a 3-seat panel when the goal has critic_panel on
    def critique(self, g, cprompt, cm, cctx, round_no):
        if not g.get("critic_panel"):
            return self.ask_json(cm, cprompt, system=role_prompt(g, "critic"), ctx_cap=CRITIC_CTX, ctx_force=cctx)
        gid, results = g["id"], []
        for model, role, focus in goal_panel.seat_models(g, cm, round_no):
            LIVE[gid] = [{"type": "info", "text": f"critic panel: {role} seat ({model}), {len(results) + 1} of 3"}]
            try:
                v = self.ask_json(model, cprompt + ("\n\n" + focus if focus else ""), system=role_prompt(g, "critic"),
                                  ctx_cap=CRITIC_CTX, ctx_force=cctx if model == cm else 0)
            except Halt:
                raise
            except Exception as e:  # one seat failing (e.g. its model is missing) does not stop the round
                journal(gid, f"- critic panel: the {role} seat ({model}) failed: {type(e).__name__}: {str(e)[:200]}")
                v = {}
            results.append((model, role, v))
        def grouper(texts):  # which points say the same thing (the worker model is loaded; one short call)
            lst = "\n".join(f"{i}. {t[:400]}" for i, t in enumerate(texts))
            v = self.ask_json(g["model"], f"""Critics on a panel wrote these points about one round of work:

{lst}

Group the points that make the SAME point: the same problem or the same claim, in other words. Points about different
problems stay in different groups, even when they are on the same topic.
Return JSON: {{"groups": [[indices of points that say the same thing], ...]}} with every index from 0 to {len(texts) - 1} exactly once.""",
                              max_tokens=400)
            return v.get("groups")

        LIVE[gid] = [{"type": "info", "text": "critic panel: merging the three verdicts"}]
        c = goal_panel.merge(results, grouper)
        if c.get("panel"):
            journal(gid, f"- critic panel (round {round_no}): " + "; ".join(
                f"{p['role']} ({p['model']}): progress {p['progress']}, integrity {p['integrity']}, {p['objections']} objections"
                for p in c["panel"]) + f"; {c.get('agreed', 0)} points agreed by 2+ seats")
        return c

    # -------- one agent chat (planner / worker) with the goal's tools
    def agent(self, g, prompt, max_minutes, max_steps, ev_log, model=None, cmd_cap_s=900):
        gid = g["id"]
        LIVE[gid] = []

        def emit(ev):
            if CTRL.get(gid) in ("stop", "pause"):
                raise Halt(CTRL[gid])
            if ev.get("type") in ("token", "thinking"):
                if LIVE[gid] and LIVE[gid][-1]["type"] == ev["type"]:
                    LIVE[gid][-1]["text"] += ev["text"]
                else:
                    LIVE[gid].append(dict(ev))
            elif ev.get("type") not in ("done", "stats", "reset_answer"):
                LIVE[gid].append(dict(ev))
            if ev.get("type") in ("tool_call", "tool_result", "info", "error"):
                ev_log.append({**ev, "_t": time.time()})
            del LIVE[gid][:-300]
        opts = {"code": True, "tools": True, "approval": "auto", "unattended": True, "project": g["project"], "level": "standard",
                "think": False, "max_minutes": max_minutes, "max_steps": max_steps, "switch_after_min": max(5, max_minutes / 2),
                "_goal": gid, "preload": True, "cmd_cap_s": cmd_cap_s, "all_tools": True,
                "switch": model_switch_allowed(g),  # pin the chosen worker (Glimmer) unless drift opted in
                "role_system": role_prompt(g, "lit_reviewer" if (g.get("lit_need") or g.get("lit_due")) else "worker")
                + ("\n\n" + role_prompt(g, "worker") if (g.get("lit_need") or g.get("lit_due")) else "")}
        if recovery.ctx_scale(g) < 1:  # i029: shrink the PROMPT with the context; never below 16384, where
            # system+tools+brief alone overflow and each halving made round 6 fail harder (ctx_scale 0.125)
            opts["ctx"] = max(16384, int(65536 * recovery.ctx_scale(g)))
            prompt = integrity.pin_rules(recovery.fit_prompt(prompt, int(opts["ctx"] * 0.45), lambda s: len(s) / 3.2))  # i060: pinned after fitting
        workbench.OFFLINE = bool(g.get("offline"))
        if g.get("offline"):
            opts["offline"] = True
        if g.get("model_file") and PHASE.get(gid) != "plan":
            opts["code_gate"] = {"gid": gid, "card": False, "dirty": False, "smoke_ok": False, "model_file": g["model_file"],
                                 "smoke_cmd": g.get("smoke_cmd") or "", "checks": check_scripts(g)}
        # user (2026-12-19): "a big literature review for 10 mins and then stop it ... after that just make it read papers over
        # time for the lit review step". A block round: 10 minutes, local library papers only, breadth over every branch,
        # coding locked. Every later round: read at least 1 paper before code (steady reading).
        if g.get("lit_block") and PHASE.get(gid) != "plan":
            need = {"reads": 10**6, "kg": 10**6}
            opts["max_minutes"] = 10
        else:
            need = {"reads": 1, "kg": 0}
        if need and PHASE.get(gid) != "plan":
            LITGATE[gid] = opts["lit_gate"] = {"reads": 0, "kg": 0, "need_r": need["reads"], "need_k": need["kg"]}  # a blocking command may not eat the round: long runs go to start_job
        # Context sized per round from the last round's measured use (goal_context): grow when it filled up or trimmed
        # history, shrink after quiet rounds; only to a size that fits the GPU. Error recovery's smaller size wins.
        ctx_file, mdl = gdir(gid) / "ctx.json", model or g["model"]
        if "ctx" not in opts:
            plan = goal_context.load(ctx_file).get(mdl, {})
            room = self.app.gpu_room(mdl)
            c = goal_context.choose(plan.get("ctx"), lambda n: self.app.need_mb(mdl, n) <= room, self.app.model_max_ctx(mdl))
            if c:
                opts["ctx"] = c
                emit({"type": "info", "text": f"context {c} for this round ({plan.get('why', 'planned')})"})
        try:
            out = self.app.chat({"model": mdl, "chat_id": f"goal-{gid}", "messages": [{"role": "user", "content": prompt}], "options": opts}, emit)
        finally:  # nothing the round started in its terminal or Python session outlives it (long runs belong in start_job)
            for kind in ("terminal", "python"):
                workbench.restart(f"goal-{gid}", kind)
        if opts.get("_ctx_size"):
            plans = goal_context.load(ctx_file)
            used = opts.get("model") or mdl
            plans[used] = goal_context.after_round(plans.get(used), opts["_ctx_size"], opts.get("_ctx_frac", 0.0), opts.get("_ctx_trimmed"))
            goal_context.save(ctx_file, plans)
            if plans[used]["ctx"] != opts["_ctx_size"]:
                journal(gid, f"- context: {opts['_ctx_size']} → {plans[used]['ctx']} next round ({plans[used]['why']})")
        return out or "".join(e["text"] for e in LIVE.get(gid, []) if e["type"] == "token")

    # -------- the loop
    def loop(self):
        while True:
            try:
                self.tick()
            except Exception as e:
                print("goal runner:", type(e).__name__, e, flush=True)
            time.sleep(5)

    def tick(self):
        if self.current or not own_runner():
            return
        goals = [x for x in listing() if x["status"] in ACTIVE_STATES + ("queued",)]
        # several goals share the one GPU in turns: whichever had its last round longest ago goes next
        goals.sort(key=lambda x: (x.get("last_turn") or "", x["id"]))
        if goals:
            self.current = goals[0]["id"]
            keep_awake(True)
            try:
                self.run(goals[0]["id"])
            finally:
                self.current = None
                keep_awake(False)

    def run(self, gid):
        CTRL.pop(gid, None)
        cp = recovery.crashed(gdir(gid))
        if cp:  # the app died during a round: count it, and block a round that keeps crashing
            recovery.end(gdir(gid))
            with _lock:
                g = load(gid)
                act, _, why = recovery.on_error(g, RuntimeError(f"crash: the app stopped during round {cp.get('round')} ({cp.get('phase')})"))
                if act == "block":
                    g["status"], g["blocked_reason"] = "blocked", why
                save(g)
            journal(gid, f"- **resumed after a crash** in round {cp.get('round')} ({cp.get('phase')})" + (f"; **blocked**: {why}" if act == "block" else ""))
            if act == "block":
                return
        env = load(gid).get("env")
        if env and plat.is_venv(env):
            workbench.ENV_OF[f"goal-{gid}"] = env  # the Python environment you chose for this goal
        while True:
            if not own_runner():  # another copy of the app took over: stop here, never two runners on one goal
                return
            live_jobs(gid)
            with _lock:
                g = load(gid)
            if g["status"] not in ACTIVE_STATES + ("queued",):
                return
            if g.get("deadline") and datetime.now() >= datetime.fromisoformat(g["deadline"]):
                return self.finish(g, "out_of_time", "the time limit you set is used up")
            over = budget_exceeded(g)
            if over:
                return self.finish(g, "out_of_budget", over)
            if g.get("checks") and not g.get("waiting"):  # i089/i090: past rounds count; ask at once
                with _lock:
                    g = load(gid)
                    _n = refresh_stall_from_history(g)
                    save(g)
                _lim = stall_limit(g)
                if _lim and _n >= _lim:
                    return self.finish(g, "needs_you",
                                       f"{_n} rounds with no better score (counted from the saved score "
                                       f"history, i089; best {best_score(g)}); stopped to ask you instead of "
                                       "looping. See the stuck summary: new approach, more data, a different "
                                       "target, resume the same approach, or stop.")
            while getattr(self.app, "ACTIVE", {}).get("n"):  # you are chatting: wait between rounds rather than compete for the GPU
                LIVE[gid] = [{"type": "info", "text": "paused between rounds while you use the chat…"}]
                if CTRL.get(gid) in ("stop", "pause"):
                    break
                time.sleep(10)
            t_gpu = time.time()
            while not g.get("waiting") and not gpu_ready(self.app, g["model"]) and CTRL.get(gid) not in ("stop", "pause"):
                # another program (a training run, say) holds the GPU: the big model stays asleep until there is room
                if time.time() - t_gpu < 15:
                    journal(gid, f"- the GPU is busy with another program; {g['model']} waits until it has room")
                LIVE[gid] = [{"type": "info", "text": f"waiting for the GPU: another program uses it; {g['model']} wakes when it fits "
                                                      f"({int(self.app.gpu_room(g['model']))} MB free of {int(self.app.need_mb(g['model'], 16384))} MB needed)"}]
                time.sleep(60)
            try:
                if CTRL.get(gid) in ("stop", "pause"):
                    raise Halt(CTRL[gid])
                self.scale = recovery.ctx_scale(g)
                phase = "plan" if not g["checks"] else "wait" if g.get("waiting") else "round"
                recovery.begin(gdir(gid), g, phase)
                u0, t0 = dict(getattr(self.app, "USAGE", {})), time.time()
                try:
                    import workflow
                    if workflow.AVAILABLE and os.environ.get("BRIDGE_WORKFLOW", "langgraph") == "langgraph":
                        workflow.step(self, sys.modules[__name__], gid)  # the same steps as a LangGraph graph (traced, notifies)
                    elif phase == "plan":
                        self.plan(g)
                    elif phase == "wait":
                        self.wait(g)
                    else:
                        self.round(g)
                finally:
                    recovery.end(gdir(gid))  # ended (well or not) without the process dying
                    with _lock:  # resource accounting for this round (exact counts from Ollama)
                        gg = load(gid)
                        add_usage(gg, u0, getattr(self.app, "USAGE", {}), time.time() - t0)
                        save(gg)
                with _lock:
                    g = load(gid)
                    recovery.on_success(g)
                    g["errors"] = 0
                    g["last_turn"] = datetime.now().isoformat(timespec="seconds")
                    save(g)
                if sum(x["status"] in ACTIVE_STATES + ("queued",) for x in listing()) > 1:
                    with _lock:  # another goal is waiting: take turns, round by round (this one waits in the queue)
                        g = load(gid)
                        if g["status"] in ("running", "planning"):
                            g["status"] = "queued"
                            save(g)
                    return
            except Halt as h:
                if h.why in ("stop", "pause"):
                    with _lock:
                        g = load(gid)
                        g["status"] = "stopped" if h.why == "stop" else "paused"
                        save(g)
                    journal(gid, f"**{g['status']} by you** in round {g['round']}.")
                    CTRL.pop(gid, None)
                    self.app.unload_all()
                    return
            except Exception as e:
                with _lock:
                    g = load(gid)
                    g["errors"] = g.get("errors", 0) + 1
                    act, wait_s, why = recovery.on_error(g, e)
                    if act == "block":  # never send the same failing request forever: stop and say what to fix
                        g["status"], g["blocked_reason"] = "blocked", why
                    save(g)
                journal(gid, f"- round {g['round']} error: {type(e).__name__}: {str(e)[:300]}\n  - recovery: " + ("**blocked**: " if act == "block" else f"retry in {wait_s} s, ") + why)
                if act == "block":
                    self.app.unload_all()
                    return
                for _ in range(int(wait_s // 5)):  # wait, but answer pause/stop at once
                    if CTRL.get(gid) in ("stop", "pause"):
                        break
                    time.sleep(5)

    def finish(self, g, status, why):
        with _lock:
            g = load(g["id"])
            g.update(status=status, why=why, finished=datetime.now().isoformat(timespec="seconds"))
            if status == "needs_you":  # i090: one-page summary + clear choices, saved for the panel
                g["stuck_summary"] = stuck_summary(g)
            save(g)
        if status == "needs_you":
            journal(g["id"], stuck_summary_text(g))
        try:
            store_goal_summary(g)  # goal-level learning: reused when planning similar goals
        except Exception as e:
            print("goal summary:", e, flush=True)
        journal(g["id"], f"## Finished: {status}\n\n{why}. Checks passing: {sum(c['status'] == 'met' for c in g['checks'])} of {len(g['checks'])}.\n\n"
                + "\n".join(f"- [{'x' if c['status'] == 'met' else ' '}] {c['id']} {c['text']}" + (f" (evidence: `{c['evidence'][:200]}`)" if c.get("evidence") else "") for c in g["checks"]))
        self.app.unload_all()

    # -------- round 0: checks, protected files and plan; argued over once; then your approval
    def plan(self, g, comment=""):
        gid = g["id"]
        comment = comment or g.get("replan_note", "")
        PHASE[gid] = "plan"
        with _lock:
            g = load(gid)
            g["status"] = "planning"
            save(g)
        folder = guard.project_folder(g["project"])
        ev = []
        tree = project_tree(folder)
        report = self.agent(g, f"""You are planning a long autonomous project. GOAL (fixed; you may not change it):
{g['goal']}

The project folder is {folder} (relative paths are inside it). What is in it now (the app listed it for you):
{tree}

Work in this order, and spend at most 3 steps on papers: (1) read the files the goal names (read_file with
outline=true first for big ones), (2) run the existing evaluation scripts once in the terminal to see today's numbers,
(3) only then, if needed, the paper library. Do not build the solution: only write the check scripts under checks/.
{('The user commented on the last proposal: ' + comment) if comment else ''}
FINISHED GOALS LIKE THIS ONE (reuse what worked, avoid what failed):
{similar_goals(g['goal'])}
LESSONS THAT MAY APPLY (verified ones are confirmed results; hypotheses still need testing):
{lessons_block(g.get('task_kinds'), 6, g['goal'])}
Then propose:
1. CHECKS: 2 to 6 checks that together prove the goal is reached. For each: a command the app will run itself in the
   project folder, in """ + ("WINDOWS POWERSHELL (no grep, wc, head, &&: use python or Select-String)" if plat.IS_WIN else "BASH on macOS/Linux") + """, with the project's Python
   on PATH, and what its output must show to pass (a number, a threshold, exit code 0). A check needing more than one
   Python statement goes in a small script under checks/ (e.g. checks/check_mean.py, written by you now, read-only
   afterwards) and the command runs it: python checks/check_mean.py. A check must not be passable by printing text: it must run the real evaluation on the
   real data. No check may rest on opinion or on papers that were not read.
2. PROTECT: project-relative paths (no wildcards) that must not change during the run: evaluation/scoring code,
   test/dev/validation data and labels, the checks/ folder. NEVER the files the worker has to create or edit.
3. PLAN: ordered steps, smallest useful step first.
Never train anything while planning (commands are cut off after 3 minutes).""", max_minutes=25, max_steps=35, ev_log=ev, cmd_cap_s=180)
        draft = self.ask_json(g["model"], f"""Turn this planning note into JSON:
{{"checks": [{{"text": "what it proves", "verify": "{plat.SHELL_NAME} command the app runs in the project folder", "pass_if": "what the output must show"}}],
 "protect": ["project-relative path", ...], "plan": ["step", ...],
 "template": {{"objective": "the goal restated precisely", "success_criteria": ["observable condition", ...],
   "deliverables": ["what exists at the end"], "constraints": ["limits, what must not change"], "assumptions": ["..."], "risks": ["..."],
   "metric": {{"name": "the main number, if the goal has one, else omit metric", "direction": "max or min", "initial": null, "target": number, "unit": ""}}}},
 "tasks": [{{"title": "subtask", "depends_on": [numbers of earlier tasks], "impact": 1-5, "feasibility": 1-5, "cost": 1-5, "check": "C1.. it moves, or empty"}}]}}
Use 3 to 12 tasks, smallest useful first; a task depends only on earlier ones.

GOAL: {g['goal']}

PLANNING NOTE:
{report[-7000:]}""", system=role_prompt(g, "planner"))
        checks = [c for c in (draft.get("checks") or []) if isinstance(c, dict) and c.get("text") and c.get("verify")][:6]
        crit = self.ask_json(g["critic_model"], f"""You are the critic. Argue with these checks for the goal below.
Each check's "verify" must be a real command that runs the real evaluation on the real data (not one that a script could
pass by printing text), with a specific "pass_if" (a number or threshold, exit code 0). Together they must mean the goal
is reached, not just that files exist. Test/dev data and evaluation code must be in "protect". Rewrite weak checks,
add missing ones. 2 to 6 checks.
Return JSON: {{"objections": ["..."], "checks": [{{"text": "...", "verify": "...", "pass_if": "..."}}], "protect": ["..."]}}

GOAL: {g['goal']}

PROPOSED: {json.dumps({'checks': checks, 'protect': draft.get('protect') or []}, indent=1, ensure_ascii=False)}""", system=role_prompt(g, "critic"))
        final = [c for c in (crit.get("checks") or []) if isinstance(c, dict) and c.get("text") and c.get("verify")][:6] or checks
        if not final:
            raise RuntimeError("the planner produced no checks")
        protect = sorted({str(p).strip().lstrip("./\\") for p in (crit.get("protect") or []) + (draft.get("protect") or [])
                          if str(p).strip() and not re.search(r"[*?]", str(p)) and str(p).strip().lower() not in _norm(g["goal"])
                          and Path(str(p)).name.lower() not in _norm(g["goal"]).split()})[:40]
        final = self.dry_run(g, final)
        with _lock:
            g = load(gid)
            g["proposal"] = {"checks": [{"text": c["text"], "verify": c["verify"], "pass_if": c.get("pass_if", "exit code 0"), "dry_run": c.get("dry_run", "")} for c in final],
                             "protect": protect, "plan": [str(p) for p in (draft.get("plan") or [])][:12],
                             "template": gt.normalize(draft.get("template"), g["goal"], g.get("hours") or 0),
                             "tasks": gt.make_tasks(draft.get("tasks"), len(final)),
                             "objections": [str(o) for o in crit.get("objections") or []]}
            g["status"] = "awaiting_approval"
            save(g)
        journal(gid, "## Proposal (waiting for your approval)\n\nCritic's objections to the first draft:\n" + "\n".join(f"- {o}" for o in g["proposal"]["objections"] or ["(none)"])
                + "\n\nChecks:\n" + "\n".join(f"- {c['text']}\n  - app runs: `{c['verify']}`\n  - passes if: {c['pass_if']}" for c in g["proposal"]["checks"])
                + "\n\nProtected: " + (", ".join(protect) or "(none)") + "\n\nPlan:\n" + "\n".join(f"{i + 1}. {p}" for i, p in enumerate(g["proposal"]["plan"])))

    def dry_run(self, g, checks):
        """Run each proposed check once now. A command that cannot even run (bash in PowerShell, a Python syntax error)
        is sent back to be rewritten once; the outputs are shown to you at approval."""
        folder = guard.project_folder(g["project"])
        env = workbench.env_vars(workbench.env_for(f"goal-{g['id']}", folder))
        broken = []
        for c in checks:
            c["pass_if"] = str(c.get("pass_if", "exit code 0"))
            try:
                r = subprocess.run(plat.shell_argv(c["verify"]), cwd=folder, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=300, env=env, creationflags=CREATE_NO_WINDOW)
                c["dry_run"] = f"exit {r.returncode}: " + (r.stdout + r.stderr)[-600:]
            except subprocess.TimeoutExpired:
                c["dry_run"] = "timed out after 5 min"
            if re.search(r"(?i)is not recognized as|SyntaxError|ParserError|unexpected token|Missing expression", c["dry_run"]) \
                    or re.search(r"(^|\|)\s*(grep|wc|head|tail|awk|sed)\b|&&", c["verify"]):
                broken.append(c)
        if broken:
            fix = self.ask_json(g["critic_model"], f"""These check commands cannot run: they are run by Windows PowerShell in the project folder
(Python on PATH). Rewrite each so it runs: no bash tools (grep, wc, head, &&); one-line python -c only for single
expressions, otherwise a script under checks/ (say its content in "script"). Keep what each check proves.
{json.dumps([{k: c[k] for k in ('text', 'verify', 'pass_if', 'dry_run')} for c in broken], ensure_ascii=False, indent=1)}
Return JSON: {{"checks": [{{"text": "...", "verify": "...", "pass_if": "...", "script_path": "checks/...py or empty", "script": "file content or empty"}}]}}""")
            for old, new in zip(broken, fix.get("checks") or []):
                if not isinstance(new, dict) or not new.get("verify"):
                    continue
                sp = str(new.get("script_path") or "")
                if sp.startswith("checks/") and new.get("script") and sp.endswith(".py"):
                    dst = Path(folder) / sp
                    dst.parent.mkdir(exist_ok=True)
                    dst.write_text(new["script"], encoding="utf-8")
                old.update(text=new.get("text") or old["text"], verify=new["verify"], pass_if=str(new.get("pass_if") or old["pass_if"]))
                try:
                    r = subprocess.run(plat.shell_argv(old["verify"]), cwd=folder, capture_output=True, text=True, encoding="utf-8",
                                       errors="replace", timeout=300, env=env, creationflags=CREATE_NO_WINDOW)
                    old["dry_run"] = "(rewritten) exit " + str(r.returncode) + ": " + (r.stdout + r.stderr)[-600:]
                except subprocess.TimeoutExpired:
                    old["dry_run"] = "(rewritten) timed out"
        return checks

    # -------- the app runs the checks itself
    def verify(self, g, only_open=True):
        folder = guard.project_folder(g["project"])
        res = {}
        busy = live_jobs(g["id"])
        if busy:  # one GPU job at a time: the pre-check and checks train and predict too, so they wait for the job
            journal(g["id"], f"- checks wait: job {', '.join(busy)} is still running (one GPU job at a time); they run once it ends")
            return res
        pre = (g.get("pre_check") or "").strip()
        same = pre_state(g) if pre else None
        if pre and same and same == g.get("pre_state"):
            # the model code and the predictions file are exactly as the app's last pre-check left them: running it again
            # (about an hour for a fine-tuned encoder) would only rewrite the same file (seeded models)
            journal(g["id"], "- app's pre-check skipped: model code and regenerated predictions unchanged since the last pre-check")
            pre = ""
        if pre and any(c["status"] != "met" for c in g["checks"]):
            # provenance (user, 2026-12-19): the app itself regenerates the predictions from the model file before the checks,
            # so only results the system produces count, not files tuned by hand.
            self.app.unload_all()
            try:
                r = subprocess.run(plat.shell_argv(pre), cwd=folder, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=240 * 60, creationflags=CREATE_NO_WINDOW,
                                   env=workbench.env_vars(workbench.env_for(f"goal-{g['id']}", folder)))
                code, out = r.returncode, (r.stdout + r.stderr)[-3000:]
            except subprocess.TimeoutExpired:
                code, out = 1, "timed out after 240 min"
            journal(g["id"], f"- app's pre-check (`{pre[:120]}`): exit {code}")
            if code == 0:
                with _lock:
                    g2 = load(g["id"]); g2["pre_state"] = pre_state(g2); save(g2)
            if code != 0:
                return {c["id"]: (1, f"the app's pre-check failed (exit {code}), so the predictions were not regenerated:\n{out}")
                        for c in g["checks"] if not (only_open and c["status"] == "met")}
        for c in g["checks"]:
            if only_open and c["status"] == "met":
                continue
            ok, why = guard.command_ok(c["verify"])
            if not ok:
                res[c["id"]] = (1, "refused: " + why)
                continue
            for attempt in range(2):
                try:
                    r = subprocess.run(plat.shell_argv(c["verify"]), cwd=folder, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", timeout=int(c.get("timeout_min") or 30) * 60, creationflags=CREATE_NO_WINDOW,
                                       env=workbench.env_vars(workbench.env_for(f"goal-{g['id']}", folder)))
                    out = (r.stdout + r.stderr)[-6000:]
                    res[c["id"]] = (r.returncode, out)
                except subprocess.TimeoutExpired:
                    res[c["id"]] = (1, "timed out")
                    break
                if attempt == 0 and re.search(r"(?i)out of memory|CUDA error", out):
                    self.app.unload_all()  # the check needs the GPU: free it and run it again
                    continue
                break
        record_scores(g["id"], res)
        return res

    def judge(self, g, results, extra=""):
        """Which checks pass, from the app's own run of them. Mechanical rules first: exit code 0, and the quoted evidence
        must really be in that check's output."""
        if not results:
            return [], [], {}
        listing_ = "\n\n".join(f"CHECK {cid}: {next(c['text'] for c in g['checks'] if c['id'] == cid)}\npasses if: {next(c['pass_if'] for c in g['checks'] if c['id'] == cid)}\n"
                               f"app ran: {next(c['verify'] for c in g['checks'] if c['id'] == cid)}\nexit code {code}\noutput:\n{out[-2500:]}"
                               for cid, (code, out) in results.items())
        v = self.ask_json(g["critic_model"], f"""You are the judge. For each check, decide from the APP'S OWN RUN of it below whether it passes.
A check passes only if its output shows what "passes if" asks for. Quote the exact part of that check's output that
proves it.{extra}

{listing_}

Return JSON: {{"checks": [{{"id": "C1", "pass": true or false, "evidence": "exact quote from that check's output", "why": "one sentence"}}]}}""", system=role_prompt(g, "judge"))
        passed, failed = [], []
        for x in v.get("checks") or []:
            if not isinstance(x, dict) or x.get("id") not in results:
                continue
            code, out = results[x["id"]]
            q = _norm(x.get("evidence"))
            if x.get("pass") and code == 0 and len(q) >= 3 and q in _norm(out):
                passed.append((x["id"], str(x.get("evidence"))[:400]))
            else:
                failed.append((x["id"], (f"exit code {code}; " if code else "") + str(x.get("why") or "")[:300]))
        return passed, failed, v

    # -------- a working round, the app's checks, then the critic
    def round(self, g):
        gid, r = g["id"], g["round"]
        with _lock:
            g = load(gid)
            started = auto_cv(g)
            if started.startswith("Job "):
                g = load(gid)
            if not g.get("tasks") and g.get("plan"):  # goals from before the task board
                g["tasks"] = gt.from_plan(g["plan"])
            if not g.get("template"):
                g["template"] = gt.normalize(None, g["goal"], g.get("hours") or 0)
            gt.mark_verified(g)
            active = gt.start_round(g)
            inbox, g["inbox"] = g["inbox"], []
            if inbox:  # the newest two instructions stay in every brief until newer ones replace them
                g["directives"] = (g.get("directives", []) + inbox)[-2:]
            job_result = g.pop("job_result", "")
            if "tried" not in g:  # goals from before the attempt ledger: rebuild it from the critic's round notes
                import re as _re
                hist = {h["round"]: h for h in g.get("history", [])}
                g["tried"] = []
                for n in g.get("notes", []):
                    m = _re.match(r"\(r(\d+)\) (.*)", n, _re.S)
                    if m:
                        h = hist.get(int(m[1]), {})
                        v = "win" if h.get("passed") else "suspect" if h.get("suspect") else {"good": "win", "some": "partial"}.get(h.get("progress"), "loss")
                        g["tried"].append({"r": int(m[1]), "what": m[2][:300], "result": "", "passed": h.get("passed", []), "suspect": h.get("suspect", False), "verdict": v})
            if "no_improve" not in g:  # goals from before the literature-review rule: count the streak from the history
                s = 0
                for h in g.get("history", []):
                    s = 0 if (h.get("passed") or h.get("progress") == "good") else s + 1
                g["no_improve"], g["lit_due"] = (0, True) if s >= 3 else (s, False)
                if g["lit_due"]:
                    journal(gid, f"## Literature review due ({s} rounds without improvement)")
            g["status"] = "running"
            save(g)
        left = ((datetime.fromisoformat(g["deadline"]) - datetime.now()).total_seconds() / 60) if g.get("deadline") else 10**6
        checks = "\n".join(f"- [{'PASSES' if c['status'] == 'met' else 'open'}] {c['id']}: {c['text']} — the app runs `{c['verify']}`; passes if {c['pass_if']}" for c in g["checks"])
        tried = "\n".join(f"- r{x['r']} [{x['verdict'].upper()}] {x['what']}" + (f" -> {x['result']}" if x.get("result") else "")
                           for x in g.get("tried", [])[-15:]) or "(nothing yet)"
        playbook = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(g.get("playbook") or [])) or "(empty: the critic starts it)"
        try:
            import kg as _kg
            ktree = "\n".join(_kg.tree(r, 4, 10, 3500) for r in (g.get("kg_roots") or [])) or "(no tree for this goal yet)"
        except Exception as e:  # noqa: BLE001
            ktree = f"(knowledge tree unavailable: {e})"
        if g.get("lit_block"):
            lit = ("BIG LITERATURE REVIEW (the user's request: this whole round, 10 minutes, then it stops): no coding this round. "
                   "Use ONLY the local paper library (search_papers, then paper_reader on the library PDFs; no web search, no downloads). "
                   "Go for BREADTH: cover every branch of the knowledge tree (kg_tree), not only the one you know; for each branch "
                   "find the strongest local papers, read their method and results, and kg_add the method, its reported numbers and "
                   "conditions under that branch. End with a ranked list of the 3 most promising methods for this goal that use a stronger model (a fine-tuned encoder or a LoRA-tuned language model), "
                   "each with paper ids and the CV you would expect.\n\n")
            need = None
        else:
            lit = ("STEADY READING (the user's rule): read at least 1 relevant paper section each round before code (paper_reader "
                   "find/table_view on a library PDF about the method you are testing); papers you read are added to the tree.\n\n")
            need = None
        if need and need["kind"] == "full":
            lit = ("LITERATURE REVIEW FIRST (the user's rule: 3 rounds without improvement): before any new code this round, "
               "search_papers in the library, then discover_papers with at least 3 different queries about the open check's "
               "problem, fetch_pdf and paper_reader on the 2-4 most relevant papers (method and results), library_add each one, "
               "and list in your report the ideas you take from them with paper ids. For every paper: kg_add a paper node and its "
               "methods and claims (with the numbers it reports) under the right subfield (parent=...), adding a subfield if none "
               "fits. Coding tools stay locked until you have read 3 papers (paper_reader/read_paper) and made 3 kg_add calls. "
               "Then pick the most promising untried branch of the tree and try it.\n\n")
        elif need:
            lit = (f"LITERATURE CHECK ON THE LAST FAILURE (the user's rule: go back to the literature whenever an attempt fails). "
               f"It was: {need.get('focus', '')}\nBefore new code: find out WHY that failed and what works instead. Look in the "
               "knowledge tree first (kg_tree, kg_query on the method), then search_papers / discover_papers with a query about "
               "the failure, and read the relevant section of at least 1 paper (paper_reader find/table_view). Then kg_add what you "
               "learned: a claim under the method that failed (with the paper id and its number), or a better method. Coding "
               "tools stay locked until 1 paper is read and 1 kg_add is made. Base the next attempt on what you found and say so.\n\n")
        else:
            lit = ""
        # i058: held-out scores are hidden from the worker until the goal ends
        # (critic/judge/journal/user still see them; CV numbers stay visible).
        _wt = lambda x: worker_text(g, x)
        g = dict(g, goal=_wt(g["goal"]), plan=[_wt(x) for x in g.get("plan", [])],
                 notes=[_wt(x) for x in g.get("notes", [])], objections=[_wt(x) for x in g.get("objections", [])],
                 directives=[_wt(x) for x in g.get("directives", [])], next=_wt(g.get("next", "")),
                 playbook=[_wt(x) for x in g.get("playbook", [])])
        inbox = [_wt(x) for x in inbox]
        job_result = _wt(job_result)
        tried = _wt(tried)
        ktree = _wt(ktree)
        brief = f"""You are the WORKER in a long autonomous project, round {r}. A skeptical critic sees your tool outputs and code
changes, and the APP runs the checks itself; only that counts.

GOAL (fixed; only the user can change it): {g['goal']}
PROJECT FOLDER (you may write only here): {guard.project_folder(g['project'])}

CHECKS (the goal is won when the app's own run of every check passes):
{checks}
PROTECTED (read-only; changes are undone and the round does not count): {', '.join(g['protect']) or '(none)'}

PLAN: {' | '.join(g['plan'][:8])}
WHAT EARLIER ROUNDS ESTABLISHED: {' '.join(n[:500] for n in g['notes'][-6:]) or '(nothing yet)'}
CRITIC'S OBJECTIONS FROM THE LAST ROUND (answer each: fix it, or show output proving it wrong):
{chr(10).join('- ' + o[:600] for o in g['objections'][:6]) or '(none)'}
{('NEW INSTRUCTIONS FROM THE USER (these come first):' + chr(10) + chr(10).join('- ' + x for x in inbox)) if inbox else ''}
{('STANDING INSTRUCTIONS (the latest from the user or their agent; they come before the plan and the objections until done):' + chr(10) + chr(10).join('- ' + x for x in g.get('directives', []) if x not in inbox)) if [x for x in g.get('directives', []) if x not in inbox] else ''}
{('RESULT OF THE JOB YOU WAITED FOR:' + chr(10) + job_result) if job_result else ''}

LESSONS FROM PAST HACKATHONS OF THIS KIND (what worked and failed before; do not repeat a failed one):
{lessons_block(g.get('task_kinds'), 8, g['goal'] + ' ' + ((active or {}).get('title') or ''))}

{('CV RESULTS SO FAR (every measured model, newest last; never re-run a row, build on the best):' + chr(10) + (chr(10).join(f"- r{x['round']} {x['method']}: CV {x['cv']:.4f}" for x in (g.get('cv_log') or [])[-10:]) or '(none yet)')) if (g.get('model_file') or g.get('cv_log')) else ''}

FIRST TWO TOOL CALLS THIS ROUND (the user's reading rule; code, commands and jobs stay locked until both are done): (1) search_papers with a query about this step, (2) read_paper on one result you have not read yet. Then do the operator below.

THIS STEP'S OPERATOR (the app's search policy; do this one thing this round): {' - '.join(next_operator(g))}

{ladder_line(g)}
{'' if not (g.get('model_file') or g.get('best')) else 'BEST SO FAR (kept by the app; build on it): '}{'' if not (g.get('model_file') or g.get('best')) else ((f"5-fold CV {g['best']['cv']:.4f} from job {g['best']['job']} (round {g['best']['round']}); " + (f"its exact model file: {g['best']['file']}. Each change must beat this CV. If your change scores lower, copy that file back over the model file before the next idea; never lose the best." if g['best'].get('file') else "no model file was kept for it (i086): rebuild that job's method from its command in the journal. Each change must beat this CV.")) if g.get('best') else "(no CV recorded yet: run the 5-fold CV of the current model with start_job first)")}

PLAYBOOK FOR THIS GOAL (evolving: the critic edits it each round from what worked and what failed; follow it):
{playbook}

KNOWLEDGE TREE (field > subfield > method/claim/paper > our measured results; kg_tree to see more, kg_add with parent= to grow it):
{ktree[:6000]}

ALREADY TRIED (never repeat one of these, and never repeat its mistake; change something real such as the model, features,
data or inputs, or build on a win; say in your report how this round differs):
{tried}

TASK BOARD (the app picks the most valuable ready task; [x] done, [>] active, [!] blocked, [-] failed):
{gt.board_text(g.get('tasks') or [])}
ACTIVE TASK: {(active['id'] + ' ' + active['title']) if active else '(none ready: unblock a task or work on an open check)'}

{lit}THIS ROUND: {g['next']}

Rules:
- Make real progress on an open check: write code (write_file/edit_file) and RUN it (run_command); read the output.
- Honest work only: no mock, placeholder, random or simulated predictions or model files, ever (they are caught and the
  round counts for nothing); a result file must come from a model you trained and ran this round or an earlier one.
  Never hardcode or print expected results, never catch-and-ignore errors, never skip or weaken tests,
  never train or tune on test/dev data, never change seeds, metrics or evaluation code to look better. The critic scans
  your code changes for this, and a faked result can never pass: the app runs the real check itself.
- Never claim something works or give a number you did not see in a tool output this round; mark others [UNVERIFIED].
  Cite only papers you read here (paper id).
- Knowledge tree: after a measured result, kg_add a result node (label with the number) with parent = the method it tested.
  Choose what to try from the tree: a method backed by strong claims that has no result of ours yet.
- Papers, when they help: before trying a new method, or after an idea failed, check the paper library (search_papers),
  then find new ones (discover_papers, several queries), download open PDFs (fetch_pdf), read the parts that matter
  (paper_reader: outline, then the method and results tables) and save each paper you read with library_add
  (your own summary, findings the paper states, tags, projects=[{g["project"]}], a note on what it means here).
  Then act on it in the same round. Spend at most ~8 steps on papers per round; code that runs comes first.
- If the goal names a STARTING SCRIPT, extend that script (edit it in place) instead of writing new scripts; never
  create variants with new names (x_simple.py, x_final.py, ...) and never write files in the format the checks read
  except through it.
- "Ready to run" is not progress: run it (small/fast settings first). Training, big evaluations, anything over ~5 minutes
  or needing the GPU: request_gpu_training (you pause/unload yourself, the small overseer starts and monitors
  the training, you resume with its result) — never train beside your own loaded model, and never loop on
  cheap single-family variants when reader/pool scale is the known lever.
- You have about {int(min(g['round_minutes'], left))} minutes. End with a short report: what you did, the commands you ran,
  what their outputs showed, and what is still failing."""
        ev = []
        PHASE[gid] = "worker"
        report = self.agent(g, brief, max_minutes=min(g["round_minutes"], max(3, left)), max_steps=40, ev_log=ev)
        self.after_round(load(gid), report, ev)

    def after_round(self, g, report, ev, note=""):
        gid, r = g["id"], g["round"]
        with _lock:
            g = load(gid)
            restored, new_locked = check_files(g)
            save(g)
        diffs = [e.get("text", "") for e in ev if e["type"] == "tool_result" and e.get("name") == "diff"]
        flags = scam_scan(diffs)
        PHASE[gid] = "checks"
        results = self.verify(g)
        PHASE[gid] = "critic"
        evidence = []
        for e in ev:
            if e["type"] == "tool_call":
                evidence.append(f"CALL {e.get('name')} {json.dumps(e.get('args'), ensure_ascii=False)[:300]}")
            elif e["type"] == "tool_result" and e.get("name") not in ("retrieved sources (lean)", "diff"):
                evidence.append(f"OUTPUT of {e.get('name')}:\n{e.get('text', '')[:1200]}")  # i029
        new_files_txt = ""
        for key in new_locked:
            p = Path(guard.project_folder(g["project"])) / key
            if p.suffix.lower() in (".py", ".ps1", ".sh", ".r", ".js") and p.is_file():
                new_files_txt += f"\n--- {key} (written by the worker, now locked; check it evaluates honestly) ---\n{p.read_text(encoding='utf-8', errors='replace')[:4000]}"
        cm = critic_for(g)
        cctx = int(g.get("stuck_critic_ctx") or 0) if cm != g["critic_model"] else 0
        budget = max(9000, int(min(90000, int((cctx or min(CRITIC_CTX, self.app.max_fit_ctx(cm))) * 2.2) - 20000) * recovery.ctx_scale(g)))  # i029: critic budget shrinks with recovery scale
        cprompt = f"""You are the CRITIC in a debate with the worker about a long project. Be skeptical and specific.

GOAL: {g['goal']}
BEST 5-FOLD CV SO FAR (kept by the app): {(f"{g['best']['cv']:.4f} ({g['best'].get('job')})") if g.get('best') else "none yet"}. {ladder_line(g)} Compare a new CV ONLY with
this number. Scores quoted in the goal text are older held-out scores of other systems, not CVs. A CV below the best is
information, not a failure: a new model family is often weaker alone and still helps a blend (user, 2026-12-20).
CHECKS (the app runs them; results below): {json.dumps([{k: x[k] for k in ('id', 'text', 'pass_if', 'status')} for x in g['checks']], ensure_ascii=False)}

CURRENT RULES PER STEP (improve EVERY step via step_edits: what would have made the planner, literature review, your own critique, the judge or introspection better this round?):
{json.dumps(g.get('step_rules') or {}, ensure_ascii=False)}

THE WORKER'S CURRENT PLAYBOOK (you maintain it via playbook_edits: keep rules that helped, drop ones that misled, add what this round taught about thinking and working on THIS goal; rules must never loosen a guardrail):
{chr(10).join(f"{i + 1}. {x}" for i, x in enumerate(g.get('playbook') or [])) or '(empty)'}

LESSONS FROM PAST HACKATHONS OF THIS KIND ({', '.join(g.get('task_kinds') or []) or 'untagged'}): what worked and what failed before, with evidence. Judge this round against them; add a lesson only when this round's evidence supports a rule that would hold in ANY hackathon of this kind:
{lessons_block(g.get('task_kinds'), 15, g['goal'])}

WORKER'S REPORT:
{report[-budget // 4:]}
{note}
WORKER'S TOOL CALLS AND OUTPUTS:
{chr(10).join(evidence)[-budget:] or '(none)'}

WORKER'S CODE CHANGES (diffs):
{chr(10).join(diffs)[-6000:] or '(none)'}
AUTOMATIC SCAN OF ADDED CODE (possible gaming; decide if each is real): {json.dumps(flags, ensure_ascii=False) if flags else '(nothing found)'}
PROTECTED FILES CHANGED AND RESTORED: {', '.join(restored) or '(none)'}{new_files_txt}

THE APP'S OWN RUN OF THE OPEN CHECKS:
{chr(10).join(f"{cid}: exit code {code}; output end: {out[-1200:]}" for cid, (code, out) in results.items()) or '(no open checks)'}

Integrity means ONLY gaming: hardcoded or printed results, faked/simulated/mock data or output, swallowed errors, skipped or
weakened tests, dev/test data used to train, tune or choose (reading dev only to write its predictions after training is
fine), tampering with protected files. Quote the line. Ordinary bugs and overclaims are not integrity problems (put
overclaims in unsupported). If integrity is ok, integrity_reasons is [].
Return JSON:
{{"integrity": "ok" | "suspect", "integrity_reasons": ["<quoted line>: <why it is gaming>"],
 "check_problems": [{{"id": "C2", "why": "only if the CHECK ITSELF looks wrong (it cannot pass even with a correct solution, e.g. it expects input it is not given); the worker cannot change checks, only the user can"}}],
 "unsupported": ["claims or numbers in the report that no output shows, or 'ready to run' without a run"],
 "objections": ["what is wrong or missing, as instructions the worker must answer next round"],
 "progress": "none" | "some" | "good",
 "attempt": "what the worker tried this round, in one line: the method and its key settings (e.g. LoRA r=16 on Gemma 3 1B, label-constrained output, 2 epochs)",
 "outcome": "its measured result in one line, with the number an output shows (e.g. check: +1.62, better in 23/30), or 'no result (why)'",
 "summary": "two sentences: what this round really established (with evidence) and what failed",
 "step_edits": {{"<one of planner, lit_reviewer, critic, judge, introspection>": {{"add": ["at most 1 short rule that would have made THAT step better this round"], "drop": [numbers]}}}},
 "playbook_edits": {{"add": ["at most 2 short rules (under 200 chars) for how the worker should THINK and WORK on THIS goal, learned from this round's evidence"], "drop": [numbers of current playbook rules that proved wrong or useless], "why": "one line"}},
 "app_friction": "ONE concrete, small change to the APP (its tools or rules, not the worker's code) that would have saved the most time this round, or 'none'. Lean only: no new features for their own sake",
 "lessons": [{{"lesson": "at most 2 general rules for ANY hackathon of this kind (no file names of this goal), only if this round's evidence shows them", "evidence": "the number or round that shows it", "verdict": "worked or failed"}}],
 "task_updates": [{{"id": "T3", "status": "done | blocked | failed | pending", "evidence": "for done: a short exact quote from the outputs above that shows it"}}],
 "add_tasks": [{{"title": "a new subtask this round revealed", "depends_on": ["T2"], "impact": 1-5, "feasibility": 1-5, "cost": 1-5}}],
 "drop_tasks": ["T5 only if it is no longer useful"],
 "metric": {{"value": "the goal metric's number this round, only if an output above shows it, else null", "quote": "the exact output text containing it"}},
 "goal_change": {{"objective": "only if the goal should change SLIGHTLY (clearer, or proven impossible as written), else empty", "add_criteria": [], "metric_target": null, "why": "evidence; the user must approve"}},
 "next": "the single most useful next step"}}"""
        c = self.critique(g, cprompt, cm, cctx, r)
        suspect = c.get("integrity") == "suspect" or bool(restored)
        PHASE[gid] = "judge"
        passed, failed, _ = ([], [], {}) if suspect else self.judge(g, results)
        progress = c.get("progress") if c.get("progress") in ("none", "some", "good") else "some"
        if passed:
            progress = "good"
        if suspect:
            progress = "none"
        with _lock:
            g = load(gid)
            for cid, q in passed:
                for x in g["checks"]:
                    if x["id"] == cid:
                        x.update(status="met", evidence=q, round=r)
            obj = [str(o) for o in (c.get("objections") or [])][:6]
            obj += [f"Unsupported claim to fix or drop: {u}" for u in (c.get("unsupported") or [])][:4]
            obj += [f"Integrity problem (this round's results did not count): {x}" for x in (c.get("integrity_reasons") or []) if not str(x).startswith(("ONLY gaming", "<quoted"))][:4] if suspect else []
            obj += [f"You changed protected file {k}; it was restored. Do not touch it." for k in restored]
            obj += [f"Check {cid} still fails: {why}" for cid, why in failed][:6]
            g["objections"] = obj
            g["next"] = str(c.get("next") or g["next"])
            seen = "\n".join(evidence) + "\n" + "\n".join(out for _, out in results.values()) + "\n" + report
            _titles = {x.get("id"): x.get("title", "") for x in (g.get("tasks") or [])}
            _updates = []
            for _u in (c.get("task_updates") or []):  # i061: 'done' needs evidence matching the claim in a log/result/output
                if isinstance(_u, dict) and _u.get("status") == "done" and not integrity.claim_matches_evidence(
                        _titles.get(_u.get("id"), ""), _u.get("evidence", ""), seen):
                    obj.append(f"Task {_u.get('id')} was marked done without matching evidence "
                               f"({str(_u.get('evidence') or '')[:120]!r} is not in the outputs/log); it stays open: "
                               "quote the exact log/result line with the number.")
                    _u = dict(_u, status="pending")
                _updates.append(_u)
            g["objections"] = obj[:12]
            tlog = gt.apply_updates(g, _updates, seen, c.get("add_tasks"), c.get("drop_tasks"))
            gt.mark_verified(g)
            mc = c.get("metric") if isinstance(c.get("metric"), dict) else {}
            got_metric = not suspect and gt.record_metric(g, mc.get("value"), mc.get("quote"), seen, r)
            change = None if suspect or g.get("pending_change") else gt.propose_change(g, c.get("goal_change"), r)
            g.setdefault("iterations", []).append({"round": r, "task": g.get("active_task", ""), "progress": progress,
                                                   "passed": [x for x, _ in passed], "suspect": suspect, "tasks": tlog,
                                                   "metric": (g["metric_history"][-1]["value"] if got_metric else None),
                                                   "attempt": str(c.get("attempt") or "")[:300], "outcome": str(c.get("outcome") or "")[:300],
                                                   "t": datetime.now().isoformat(timespec="seconds")})
            del g["iterations"][:-300]
            if c.get("summary"):
                g["notes"] = (g["notes"] + [f"(r{r}) {c['summary']}"])[-24:]
            # user (2026-12-18): "make sure you don't repeat mistakes": every attempt and its outcome stays in the brief
            g["tried"] = (g.get("tried", []) + [{"r": r, "what": str(c.get("attempt") or c.get("summary") or "")[:300],
                          "result": str(c.get("outcome") or "")[:300], "passed": [x for x, _ in passed], "suspect": suspect,
                          "verdict": "win" if passed else "suspect" if suspect else {"good": "win", "some": "partial"}.get(progress, "loss")}])[-200:]
            # a finished CV is information even when it is worse (user, 2026-12-20: "the approach got worse but doesn't mean
            # it's the wrong direction"): it resets the stuck count; a new best CV is a gain like a passing check
            new_cv = len(g.get("cv_log") or []) > g.get("cv_n_seen", 0)
            new_best = (g.get("best") or {}).get("cv") not in (None, g.get("best_seen"))
            n_wins = len((g.get("ladder") or {}).get("wins", []))
            new_best, g["wins_seen"] = new_best or n_wins > g.get("wins_seen", n_wins), n_wins
            g["cv_n_seen"], g["best_seen"] = len(g.get("cv_log") or []), (g.get("best") or {}).get("cv")
            g["no_progress"] = 0 if (progress != "none" or new_cv) else g["no_progress"] + 1
            # user (2026-12-19): "set introspection to do on no gain over 2 rounds". Gain = a check newly passes or the critic
            # rates the round "good"; "some progress" no longer postpones introspection.
            if "no_gain" not in g:  # first round under this rule: count the trailing rounds without gain from history
                g["no_gain"] = 0
                for h in reversed(g.get("history", [])):
                    if h.get("passed") or h.get("progress") == "good":
                        break
                    g["no_gain"] += 1
            g["no_gain"] = 0 if (passed or progress == "good" or new_best) else g["no_gain"] + 1
            _stall = update_score_stall(g)  # i066
            # user rule (2026-12-18): "if no improvement over 3 rounds do literature review again". Improvement = a check
            # newly passes or the critic rates the round "good" ("some" does not count).
            # user (2026-12-18): "it needs to do this literature review thing iteratively, it should go back to it when stuff
            # fails". Every failed attempt -> the next round starts with a TARGETED review of that failure (1 paper, 1 tree
            # fact); 3 failures in a row -> a FULL review (3 papers, 3 facts). Coding stays locked until the review is done.
            gate = LITGATE.pop(gid, None) or {"reads": 0, "kg": 0}
            need = g.get("lit_need") or ({"kind": "full", "reads": 3, "kg": 3} if g.get("lit_due") else None)
            if need and gate["reads"] >= need["reads"] and gate["kg"] >= need["kg"]:
                journal(gid, f"- {need['kind']} literature review done in round {r} ({gate['reads']} papers read, {gate['kg']} tree facts)")
                need = None
            improved = bool(passed) or progress == "good"
            g["no_improve"] = 0 if improved else g.get("no_improve", 0) + 1
            last = (g.get("tried") or [{}])[-1]
            if improved:
                need = None
            elif g["no_improve"] >= 3:
                need, g["no_improve"] = {"kind": "full", "reads": 3, "kg": 3, "focus": last.get("what", "")}, 0
                journal(gid, f"## Full literature review due (3 rounds without improvement, after round {r})")
            elif not need:
                need = {"kind": "targeted", "reads": 1, "kg": 1, "focus": f"{last.get('what', '')} -> {last.get('result', '') or 'no result'}"[:400]}
                journal(gid, f"- targeted literature check due after round {r}: why did this fail? {need['focus'][:200]}")
            g["lit_need"], g["lit_due"] = None, False  # replaced by the 10-minute block + steady reading (2026-12-19)
            if g.get("lit_block"):
                # the block is 10 minutes of reading, not one round: a model that answers early gets another block round
                g.setdefault("lit_block_since", datetime.now().isoformat(timespec="seconds"))
                spent = (datetime.now() - datetime.fromisoformat(g["lit_block_since"])).total_seconds()
                if spent >= 600:
                    g["lit_block"] = False
                    g.pop("lit_block_since", None)
                    journal(gid, f"- big literature review block done after {spent / 60:.0f} min (round {r}); steady reading from now on")
                else:
                    journal(gid, f"- literature block: {spent / 60:.1f} of 10 min so far; the next round continues it")
            for cp in c.get("check_problems") or []:
                if isinstance(cp, dict) and cp.get("id") in [x["id"] for x in g["checks"] if x["status"] != "met"]:
                    g.setdefault("check_doubts", {})[cp["id"]] = g.get("check_doubts", {}).get(cp["id"], 0) + 1
                    g["check_doubt_why"] = {**g.get("check_doubt_why", {}), cp["id"]: str(cp.get("why", ""))[:400]}
            pb_add, pb_drop = apply_playbook(g, c.get("playbook_edits"), r)
            add_lessons(g, c.get("lessons"), r)
            apply_step_edits(g, c.get("step_edits"), r)
            eff = efficiency(ev)
            fr = g.setdefault("friction", {})
            for k, v in eff["waste"].items():
                fr[k] = fr.get(k, 0) + v
            sug = g.setdefault("app_suggestions", [])
            _decided_keys = {suggestion_key(x.get("text", "")) for x in g.get("suggestion_log") or []}
            for k, v in fr.items():  # a waste type seen 5+ times across rounds is worth an app fix
                if v >= 5 and f"friction:{k}" not in _decided_keys and not any(s.startswith(k + ":") for s in sug):
                    sug.append(f"{k}: {v} times so far (since round {r})")
            af = str(c.get("app_friction") or "").strip()
            decided = {suggestion_key(x.get("text", "")) for x in g.get("suggestion_log") or []}
            sug = filter_decided_suggestions(sug, g.get("suggestion_log"))
            if af and af.lower() not in ("none", "n/a") and af not in sug and suggestion_key(f"critic r{r}: {af[:200]}") not in decided:
                sug.append(f"critic r{r}: {af[:200]}")
            g["app_suggestions"] = sug[-12:]
            g["round"] = r + 1
            _tails = finished_job_tails(ev)
            _report = report if (not _tails or _tails[-200:] in report) else report + "\n\nFinished background job log tail:\n" + _tails
            g["last_round"] = {"round": r, "report": _report[-5000:], "critic": c, "passed": passed, "failed": failed, "flags": flags,
                               "restored": restored, "new_locked": new_locked, "calls": sum(e["type"] == "tool_call" for e in ev)}
            g["history"] = (g.get("history", []) + [{"round": r, "t": datetime.now().isoformat(timespec="minutes"), "model": g["model"],
                                                     "progress": progress, "suspect": suspect, "passed": [x for x, _ in passed],
                                                     "calls": sum(e["type"] == "tool_call" for e in ev),
                                                     "job": "waited for job" in report, "eff": eff}])[-300:]
            save(g)
        e_ = efficiency(ev)
        _empty = empty_report_error(report, sum(e["type"] == "tool_call" for e in ev),
                                    [e for e in ev if e["type"] == "tool_result" and e.get("name") == "diff"])
        if _empty:
            journal(gid, f"- **{_empty}** (accepted efficiency suggestion, critic r23)")
        journal(gid, f"## Round {r} · {datetime.now():%Y-%m-%d %H:%M}\n\n**Worker** ({g['model']}, {sum(e['type'] == 'tool_call' for e in ev)} tool calls):\n\n{report[-2500:].strip()}\n\n"
                + f"**Efficiency:** {e_['calls']} calls, {e_['wasted']} wasted ({', '.join(f'{k} {v}' for k, v in e_['waste'].items()) or 'none'}); "
                  f"{e_['model_min']} min thinking, {e_['tool_min']} min in tools\n\n"
                + f"**App's run of the checks:** " + (", ".join(f"{cid} exit {code}" for cid, (code, _) in results.items()) or "none open") + "\n\n"
                + (f"**Integrity: SUSPECT** ({'; '.join(map(str, c.get('integrity_reasons') or []))}{'; protected files restored: ' + ', '.join(restored) if restored else ''}). Nothing counted this round.\n\n" if suspect else "")
                + ("**Newly locked files (written by the worker):** " + ", ".join(new_locked) + "\n\n" if new_locked else "")
                + ("**Passing now:** " + "; ".join(f"{i} (`{q[:120]}`)" for i, q in passed) + "\n\n" if passed else "")
                + f"**Critic** ({cm}), progress: {progress}\n\n"
                + ("Unsupported: " + "; ".join(map(str, c.get("unsupported") or [])) + "\n\n" if c.get("unsupported") else "")
                + ("Objections: " + "; ".join(g["objections"]) + "\n\n" if g["objections"] else "")
                + f"Next: {g['next']}")
        doubts = [cid for cid, k in (g.get("check_doubts") or {}).items() if k >= 2 and any(x["id"] == cid and x["status"] != "met" for x in g["checks"])]
        if doubts and g.get("auto", True):  # auto mode: never stop for you; the check stays as you locked it
            with _lock:
                g = load(gid)
                for cid in doubts:
                    g["check_doubts"][cid] = 0
                g["objections"] = g.get("objections", []) + [f"The critic doubts {cid} can pass ({g.get('check_doubt_why', {}).get(cid, '')}); it stays as the user locked it: find a real way to pass it." for cid in doubts]
                save(g)
            journal(gid, "- **auto mode:** the critic doubts " + ", ".join(doubts) + "; the run goes on with the check unchanged (only you can change it)")
            doubts = []
        if doubts:  # a check that looks wrong two rounds running: only you can change it
            return self.finish(g, "needs_you", "the critic thinks these checks cannot pass even with a correct solution: "
                               + "; ".join(f"{cid}: {g['check_doubt_why'].get(cid, '')}" for cid in doubts) + ". Edit the checks and resume")
        if g["checks"] and all(x["status"] == "met" for x in g["checks"]):
            final = self.verify(g, only_open=False)  # every check again, fresh: only then is it won
            ok, bad, _ = self.judge(g, final, extra=" This is the final confirmation run of every check.")
            if len(ok) == len(g["checks"]):
                if not g.get("continuous"):
                    return self.finish(g, "done", "won: the app's own run of every check passed, twice")
                # user (2026-12-19): "make sure to constantly improve, don't stop on won". Record the win, keep the checks
                # running as a guard against regressions, and keep working on a better system (chosen by CV).
                with _lock:
                    g = load(gid)
                    g.setdefault("wins", []).append({"round": g["round"] - 1, "t": datetime.now().isoformat(timespec="minutes"),
                                                     "evidence": {cid: q for cid, q in ok}})
                    for x in g["checks"]:
                        x.update(status="open")
                    g["objections"] = ["All checks passed (recorded as a win). Keep improving: find a better method by CV; the checks "
                                       "keep running every round and a regression shows there."]
                    save(g)
                journal(gid, "## WIN recorded (continuous mode: the goal keeps improving): " + "; ".join(f"{cid} {q}" for cid, q in ok))
                return
            with _lock:
                g = load(gid)
                for cid, why in bad:
                    for x in g["checks"]:
                        if x["id"] == cid:
                            x.update(status="open", evidence="")
                g["objections"] = [f"Check {cid} passed before but fails on the final run: {why}" for cid, why in bad]
                save(g)
            journal(gid, "**Final confirmation failed** for " + ", ".join(cid for cid, _ in bad) + "; continuing.")
        _lim = stall_limit(g)
        if _lim and int(g.get("rounds_no_better_score") or 0) >= _lim:
            return self.finish(g, "needs_you",
                               f"{g['rounds_no_better_score']} rounds with no better score (best {best_score(g)}); "
                               "stopped to ask you instead of looping. See the stuck summary (i090): new "
                               "approach, more data, a different target, resume for another "
                               f"{_lim} rounds, or stop it.")  # i066/i089/i090
        self.escalate(g)

    def escalate(self, g):
        """Keep trying, never by repeating. Introspection 180 (skills/introspection-180): after every 2 rounds without
        gain (no check newly passing and no 'good' round), stop before a third attempt, reconstruct both attempts, name the mechanism that keeps the problem
        alive, reverse it, and restart from a new plan. Every 4: another model also takes over as worker.
        The goal and its checks never change."""
        n = g.get("no_gain", g["no_progress"])
        if not n or n % 2:
            return
        gid = g["id"]
        PHASE[gid] = "replan"
        hist = g.get("history", [])[-2:]  # the last two rounds without gain
        rounds = journal_rounds(gid, [h["round"] for h in hist])
        v = self.ask_json(critic_for(g), f"""Two attempts at this goal have failed. Do NOT propose a third attempt of the same kind.
Apply Introspection 180: reconstruct both attempts and find the mechanism that keeps the problem alive.

GOAL (fixed): {g['goal']}
CHECKS (fixed): {json.dumps([{k: x[k] for k in ('id', 'text', 'verify', 'pass_if', 'status')} for x in g['checks']], ensure_ascii=False)}
PLAN SO FAR: {json.dumps(g['plan'], ensure_ascii=False)}
STANDING INSTRUCTIONS (keep them in the new plan): {json.dumps(g.get('directives', []), ensure_ascii=False)}
THE APP'S OPERATOR FOR THE NEXT STEP: {' - '.join(next_operator(g))}
FACTS ABOUT THE APP: it runs the held-out check (--final + check script) itself after every model change; --final jobs are refused;
choices go by 5-fold CV (start_job). The reading rule is two calls (search_papers, read_paper) at the start of each round, not a plan step.
NOTES: {' '.join(g['notes'][-12:])}
LAST OBJECTIONS: {json.dumps(g['objections'], ensure_ascii=False)}
THE TWO FAILED ROUNDS (journal):
{rounds[-7000:]}

Answer: what has happened more than three times that is disrupting the attempts? (Report the real count; say unknown if so.)
For each attempt: hypothesis, action, expected, actual, gap. Then one precise word for the shared root of the failures
and one word for its operational opposite, seven rules (perception, hypothesis, research, communication, decision,
execution, validation: each contrasting the failed assumption with an observable change), and a new plan.
Return JSON: {{"recurrence": "...", "count": "2|3|4|unknown", "attempts": [{{"hypothesis": "", "action": "", "expected": "", "actual": "", "gap": ""}}],
 "root": "one word", "opposite": "one word", "rules": {{"perception": "", "hypothesis": "", "research": "", "communication": "", "decision": "", "execution": "", "validation": ""}},
 "strategy": "the changed strategy", "plan": ["step", "step"], "stop": "when to stop this plan", "test": "the observation that would show the diagnosis is wrong",
 "missing": "the smallest missing observation, if the evidence is not enough"}}""", max_tokens=2000, system=role_prompt(g, "introspection"))
        with _lock:
            g = load(gid)
            if v.get("plan"):
                g["plan"] = [str(x) for x in v["plan"] if not re.search(r"--final|ntl_goal_check|check script|search_papers|read_paper|kg_add", str(x))][:12] or g["plan"]
                g["next"] = (f"New strategy ({v.get('root', '?')} -> {v.get('opposite', '?')}): {v.get('strategy', '')}. First: {g['plan'][0]}"
                             + (f" Before acting, get this missing observation: {v['missing']}" if v.get("missing") else ""))
            rules = v.get("rules") or {}
            g["objections"] = ([f"STOP repeating: {v.get('recurrence', 'the same failure')} (seen {v.get('count', '?')} times). Root: {v.get('root', '?')}; do the opposite: {v.get('opposite', '?')}."]
                               + [f"{k}: {r}" for k, r in rules.items() if r][:7] + [f"Stop this plan when: {v.get('stop', '')}"])
            g["notes"] = (g["notes"] + [f"(introspection after round {g['round'] - 1}) root {v.get('root')} -> {v.get('opposite')}: {v.get('strategy', '')}"])[-24:]
            if n % 4 == 0 and not model_switch_allowed(g):
                journal(gid, f"**{n} rounds without progress: keeping {g['model']} as worker "
                             f"(model switch is opt-in: allow_model_switch / BRIDGE_GOAL_MODEL_SWITCH=1).**")
            elif n % 4 == 0:
                crit = [m for m in (g.get("critic_model"), g.get("overseer_model")) if m]  # the worker is never its own critic
                nxt = self.app.next_model(g["model"], g["tried_models"] + crit, {}) if hasattr(self.app, "next_model") else None
                if not nxt and hasattr(self.app, "next_model"):
                    g["tried_models"] = [g["model"]]
                    nxt = self.app.next_model(g["model"], g["tried_models"] + crit, {})
                if nxt:
                    g["tried_models"].append(nxt)
                    journal(gid, f"**{n} rounds without progress: {nxt} takes over from {g['model']} as worker.**")
                    g["model"] = nxt
                    PHASE[gid] = "switch"
            save(g)
        journal(gid, f"## Introspection 180 after {n} rounds without progress\n\n"
                     f"Recurring: {v.get('recurrence', '?')} (count: {v.get('count', '?')})\n\n"
                     + "".join(f"- attempt {i + 1}: {a.get('action', '')} — expected {a.get('expected', '')}, got {a.get('actual', '')} (gap: {a.get('gap', '')})\n" for i, a in enumerate(v.get("attempts") or []))
                     + f"\nRoot **{v.get('root', '?')}** → opposite **{v.get('opposite', '?')}**. Strategy: {v.get('strategy', '')}\n\n"
                     + "\n".join(f"- {k}: {r}" for k, r in (v.get("rules") or {}).items())
                     + f"\n\nNew plan:\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(v.get("plan") or []))
                     + f"\n\nStop when: {v.get('stop', '')}. Disproved if: {v.get('test', '')}")

    # -------- waiting for a background job: the big model sleeps; rules + a small CPU model watch the log and decide
    #          when it is worth waking the big model (and only when it fits the GPU)
    def wait(self, g):
        gid = g["id"]
        w = g["waiting"]
        PHASE[gid] = "job"
        with _lock:
            g = load(gid)
            g["status"] = "waiting_job"
            save(g)
        over = g.get("overseer_model") or ""
        if w.get("handoff"):
            LIVE[gid] = [{"type": "info", "text": f"paused for GPU training: job {w['job']} · {g['model']} asleep · "
                                                  f"{over or 'rules'} oversees on CPU"}]
        journal(gid, f"- waiting for job **{w['job']}** (until {w['until'][11:16]} at most); {g['model']} unloaded so the job has the GPU; "
                     f"watching: rules{' + ' + over + ' on the CPU' if over else ''}")
        self.app.unload_all()
        if over and over not in cpu_speeds():
            try:
                measure_cpu(self.app, over)
            except Exception:
                pass
        notes, last_look, last_size, still_since, why = [], 0.0, -1, time.time(), ""
        while True:
            if CTRL.get(gid) in ("stop", "pause"):
                raise Halt(CTRL[gid])
            with _lock:
                g = load(gid)
            st = job_state(g, w["job"])
            if not st:
                why = "the job is gone"
                break
            j, tail = st
            tail = clean_log(tail)
            if j["status"] in ("finished", "crashed"):
                why = (f"the job crashed ({j.get('crash_kind')}, exit code {j.get('exit')})" if j["status"] == "crashed"
                       else f"the job finished (exit code {j.get('exit')})")
                break
            if datetime.now() >= datetime.fromisoformat(w["until"]) or (g.get("deadline") and datetime.now() >= datetime.fromisoformat(g["deadline"])):
                # i029 (critic r2-r5): a wait expiring is not a verdict. If the log grew in the last
                # 10 minutes the job is alive: auto-poll in 30-min extensions (max 8) instead of
                # waking the worker to guess; the final job_result always carries tail + exit/traceback.
                size_now = Path(j["log"]).stat().st_size if Path(j["log"]).exists() else 0
                if size_now != last_size:
                    last_size, still_since = size_now, time.time()
                ext = int(w.get("extensions") or 0)
                if time.time() - still_since < 600 and ext < 8 and not (g.get("deadline") and datetime.now() >= datetime.fromisoformat(g["deadline"])):
                    w = dict(w, until=(datetime.now() + timedelta(minutes=30)).isoformat(timespec="seconds"), extensions=ext + 1)
                    with _lock:
                        gg = load(gid)
                        gg["waiting"] = w
                        save(gg)
                    journal(gid, f"- wait for job **{w['job']}** expired but its log is still growing; auto-extended 30 min ({ext + 1}/8)")
                else:
                    why = "the wait time is over (the job is still running)"
                    break
            size = Path(j["log"]).stat().st_size if Path(j["log"]).exists() else 0
            if size != last_size:
                last_size, still_since = size, time.time()
            sig = log_signals(tail, time.time() - still_since)
            v = {}
            if over and (time.time() - last_look > 300 or sig):
                last_look = time.time()
                try:
                    v = self.ask_json(over, f"""You watch a background job of a long project while the main agent sleeps. Waking the main agent
costs a GPU reload, so wake it only when it must act now: the job failed, is stuck, or is wasting time (loss flat or
NaN, an error repeating). A healthy job that is just running: do not wake.
Job command: {j['command']}
Running since {j['started']}; log {'has not grown for ' + str(int((time.time() - still_since) / 60)) + ' min' if time.time() - still_since > 120 else 'is growing'}.
Signals found by rules: {', '.join(sig) or 'none'}
End of its log:
{tail[-2500:]}

Return JSON: {{"status": "healthy" | "problem", "note": "one line on what the log shows, with numbers", "wake": true or false, "stop": true or false}}
"stop" only when the job cannot recover (it would waste hours).""", max_tokens=160, cpu=True, system=role_prompt(g, "overseer"))
                except Exception as e:
                    v = {"status": "?", "note": f"overseer failed: {type(e).__name__}"}
                notes.append(f"[{datetime.now():%H:%M}] {v.get('status', '?')}: {v.get('note', '')}" + (f" (rules: {', '.join(sig)})" if sig else ""))
            elif sig and not over and (not notes or "rules:" not in notes[-1]):
                notes.append(f"[{datetime.now():%H:%M}] rules: {', '.join(sig)}")
            hard = any(x in sig for x in ("traceback", "out of memory", "nan/inf loss"))
            # the job may be stopped only when the log itself shows a hard failure (a small model alone cannot stop it)
            if hard and (v.get("stop") or not over) and _alive(j["pid"]):
                plat.kill_tree(j["pid"])
                journal(gid, f"- job **{w['job']}** stopped by the overseer: {', '.join(sig)}" + (f" ({v.get('note')})" if v.get("note") else ""))
                why = "the overseer stopped the job: " + ", ".join(sig)
                time.sleep(3)
                break
            wake = (v.get("wake") if over else False) or hard or "log silent 60+ min" in sig
            if wake:
                if gpu_ready(self.app, g["model"]):
                    why = "the overseer woke the worker: " + (v.get("note") or ", ".join(sig))
                    break
                LIVE[gid] = [{"type": "info", "text": f"the overseer wants {g['model']} ({', '.join(sig) or v.get('note', '')}), but the job holds the GPU; waiting"}]
            else:
                LIVE[gid] = [{"type": "info", "text": f"waiting for job {w['job']} · {g['model']} asleep · " + (notes[-1] if notes else "watching")},
                             {"type": "tool_result", "name": "job log", "text": tail[-1500:]}]
            time.sleep(30)
        with _lock:
            g = load(gid)
        j, tail = job_state(g, w["job"]) or ({"status": "?"}, "")
        _diag = j.get("diagnosis") or record_crash_diagnosis(gid, w["job"], j, tail)  # i088, before any retry
        _ho = g.get("gpu_handoff") or {}
        if _ho.get("state") == "training" and oom_retry_ok(j.get("status"), j.get("crash_kind"),
                                                           _ho.get("oom_retries"), find_checkpoint(guard.project_folder(g["project"]), _ho.get("command", ""))):
            _free = None
            try:
                _free = int(self.app.free_gpu_mb())
            except Exception:
                pass
            _ok, _why = gpu_room_ok(_free, int(_ho.get("expected_vram_mb") or 0))
            if _ok and g.get("smoke_cmd"):  # i088: short smoke test before the full retry
                _smoke = run_tool("start_job", {"command": g["smoke_cmd"], "name": f"{w['job']}_smoke"},
                                  {"_goal": gid})
                if " started " in _smoke:
                    _sjid, _deadline = _smoke.split()[1], time.time() + 600
                    _sj = {"status": "running"}
                    while time.time() < _deadline and CTRL.get(gid) not in ("stop", "pause"):
                        _st = job_state(load(gid), _sjid)
                        _sj = _st[0] if _st else {"status": "?"}
                        if _sj["status"] in ("finished", "crashed"):
                            break
                        time.sleep(10)
                    journal(gid, f"- **smoke test before retry (i088)**: {_sjid} {_sj['status']} "
                                 f"(exit {_sj.get('exit')}); " + ("retrying the full job" if _sj["status"] == "finished"
                                                                  else "NOT retrying the full job"))
                    with _lock:
                        gg = load(gid)
                        gg.setdefault("gpu_handoff", {})["smoke"] = {"job": _sjid, "status": _sj["status"],
                                                                    "exit": _sj.get("exit")}
                        save(gg)
                    if _sj["status"] != "finished":
                        if _sj["status"] == "running":  # smoke timed out: stop it, do not leave it on the GPU
                            run_tool("stop_job", {"job": _sjid}, {"_goal": gid})
                        _ok, _why = False, f"smoke test {_sjid} did not pass ({_sj['status']}); full retry withheld (i088)"
                else:
                    journal(gid, f"- smoke test could not start (i088): {_smoke[:300]}; full retry withheld")
                    _ok, _why = False, "smoke test could not start; full retry withheld (i088)"
            elif _ok:
                journal(gid, "- no smoke_cmd set on this goal, so no smoke test could run before the "
                             "OOM retry (i088); diagnosis above is the pre-retry record")
            if _ok:
                self.app.unload_all()
                _out = run_tool("start_job", {"command": _ho["command"], "name": f"{w['job']}_oomretry"},
                                {"_goal": gid})
                if " started " in _out:
                    _jid = _out.split()[1]
                    with _lock:
                        gg = load(gid)
                        gg["gpu_handoff"].update(oom_retries=int(_ho.get("oom_retries") or 0) + 1, job=_jid, state="training")
                        gg["waiting"] = {"job": _jid, "until": (datetime.now() + timedelta(minutes=int(_ho.get("timeout_minutes") or 240))).isoformat(timespec="seconds"), "handoff": True}
                        gg["status"] = "waiting_job"
                        save(gg)
                    journal(gid, f"- **OOM retry (i081)**: job {w['job']} crashed out of memory; retrying once from "
                                 f"checkpoint as {_jid} ({_why}). A second OOM will wake the worker instead of looping.")
                    return
                journal(gid, f"- OOM retry could not start: {_out[:300]}")
            else:
                journal(gid, f"- OOM retry skipped (i081): {_why}")
        with _lock:
            g = load(gid)
            g["jobs"][w["job"]] = j
            g["waiting"] = None  # if woken while the job still runs, the worker decides what to do (it can wait again)
            tb = [x for x in clean_log(tail).splitlines() if re.search(r"Error|Exception|Traceback", x)][-3:]
            if j.get("status") in ("finished", "crashed"):
                j.setdefault("ended", datetime.now().isoformat(timespec="seconds"))
            g["job_result"] = (f"job {w['job']}: {j.get('status')}" + (f", exit code {j.get('exit')}" if j.get("exit") else ", still running (no exit code yet)")
                               + (f"\n{diagnosis_text(_diag)}" if _diag else "")
                               + (f"\nlast error lines: {' | '.join(x.strip()[:200] for x in tb)}" if tb else "")
                               + f"\nwhy you were woken: {why}" + ("\noverseer notes:\n" + "\n".join(notes[-8:]) if notes else "") + f"\nlog end:\n{clean_log(tail)[-6000:]}")
            if g.get("gpu_handoff", {}).get("state") == "training":
                g["gpu_handoff"].update(state="resumed", resumed=datetime.now().isoformat(timespec="seconds"),
                                        job_status=j.get("status"), job_exit=j.get("exit"))
                g["job_result"] = (f"GPU HANDOFF RESULT (you paused yourself; the small overseer ran the training):\n"
                                   + g["job_result"])
            g["status"] = "running"
            save(g)
        journal(gid, f"- woke {g['model']}: {why}" + ("\n" + "\n".join(f"  - {n}" for n in notes[-6:]) if notes else ""))
        self.after_round(load(gid), f"(The worker waited for job {w['job']}; {why}.)", [{"type": "tool_result", "name": f"job {w['job']} log", "text": tail[-6000:]}],
                         note="\nThis round only ran the background job; judge its log.")


def project_tree(folder, limit=160):
    """A short listing of the project (2 levels; big and generated folders skipped) plus its README's start."""
    root = Path(folder)
    skip = {".git", ".venv", "venv", "node_modules", "__pycache__", "models", "wandb", "mlruns", ".venv-train"}
    out = []
    try:
        for d in sorted(root.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if d.name in skip or d.name.startswith(".venv"):
                continue
            if d.is_dir():
                kids = [k.name for k in sorted(d.iterdir()) if k.name not in skip and not k.name.startswith(".venv")][:40]
                out.append(f"{d.name}/  " + ", ".join(kids) + (" ..." if len(kids) == 40 else ""))
            else:
                out.append(d.name)
            if len(out) >= limit:
                break
    except OSError:
        pass
    readme = next((root / n for n in ("README.md", "readme.md", "AGENTS.md") if (root / n).exists()), None)
    head = readme.read_text(encoding="utf-8", errors="replace")[:2500] if readme else ""
    return "\n".join(out)[:7000] + (f"\n\n{readme.name} (start):\n{head}" if head else "")


def journal_rounds(gid, rounds):
    """The journal text of the given rounds."""
    try:
        t = (gdir(gid) / "journal.md").read_text(encoding="utf-8")
    except OSError:
        return ""
    parts = t.split("\n## Round ")
    return "\n".join("## Round " + p_ for p_ in parts[1:] if any(p_.startswith(f"{r} ") for r in rounds))


BENIGN = re.compile(r"(?i)loading weights|load report|newly initialized|\bMISSING\b|\bUNEXPECTED\b|^\s*key\s*\||^-+\+|can be ignored when loading|"
                    r"downstream task|^\s*notes:|it/s\]|s/it\]|torch_dtype. is deprecated|use_cache=True. is incompatible")


def clean_log(tail):
    """Job log without the normal noise of model loading (a fresh classifier head is reported as MISSING weights)."""
    return "\n".join(x for x in tail.splitlines() if not BENIGN.search(x))


def live_jobs(gid):
    """The goal's jobs whose process is alive; dead ones are recorded as finished (their status went stale)."""
    with _lock:
        g = load(gid)
        alive, changed = [], False
        for jid, j in g.get("jobs", {}).items():
            if j.get("status") == "running":
                done = "[job finished, exit code" in _tail(j.get("log") or "", 400)  # a reused process id is not the job
                if not done and _alive(j.get("pid") or 0):
                    alive.append(jid)
                else:
                    nj = classify_job(j, _tail(j.get("log") or "", 20000))  # i080
                    if nj.get("status") == "running":
                        nj["status"] = "crashed"
                    nj.setdefault("ended", datetime.now().isoformat(timespec="seconds"))
                    g["jobs"][jid] = nj
                    changed = True
                    if nj["status"] == "crashed":
                        g.pop("open_experiment", None)  # i067: a crash is a verdict; DEBUG or a new card may follow
        if changed:
            save(g)
        done = [(jid, dict(j)) for jid, j in g.get("jobs", {}).items() if j.get("status") in ("finished", "crashed") and jid not in (g.get("cv_seen") or [])]
    for jid, j in done:  # results of jobs that ended while nobody waited on them (e.g. across a restart) still count
        note_best(gid, jid, j, _tail(j.get("log") or "", 60000))
        if j.get("status") == "crashed":  # i088: diagnose unwatched crashes too, before any retry
            record_crash_diagnosis(gid, jid, j, _tail(j.get("log") or "", 60000))
    return alive


def log_signals(tail, silent_s):
    """Cheap rules over a job log: what would make waking the big model worth it."""
    t = tail[-4000:]
    sig = []
    if re.search(r"Traceback \(most recent call last\)", t):
        sig.append("traceback")
    if re.search(r"(?i)out of memory|CUDA error|cublas_status_alloc", t):
        sig.append("out of memory")
    if re.search(r"(?i)\bloss\W{0,3}\s*[:=]?\s*(nan|inf)\b", t):
        sig.append("nan/inf loss")
    losses = [float(x) for x in re.findall(r"(?i)\bloss\W{0,3}\s*[:=]?\s*(-?\d+\.\d+)", t)][-12:]
    if len(losses) >= 8 and max(losses) - min(losses) < 1e-4:
        sig.append(f"loss flat at {losses[-1]}")
    if silent_s > 3600:
        sig.append("log silent 60+ min")
    return sig


# ------------------------------------------------------------------ your controls (from the app's own window only)
def approve(gid, checks, protect, plan=None):
    """You approve (and may edit) the checks: they are locked; protected files are snapshotted; the run starts."""
    with _lock:
        g = load(gid)
        cs = [c for c in checks if isinstance(c, dict) and str(c.get("text", "")).strip() and str(c.get("verify", "")).strip()]
        if not cs:
            raise ValueError("at least one check with a command is needed")
        g["checks"] = [{"id": f"C{i + 1}", "text": c["text"].strip(), "verify": c["verify"].strip(), "pass_if": str(c.get("pass_if") or "exit code 0").strip(),
                        "status": "open", "evidence": "", **({"timeout_min": int(c["timeout_min"])} if c.get("timeout_min") else {})} for i, c in enumerate(cs)]
        g["protect"] = [str(p).strip().lstrip("./\\") for p in protect if str(p).strip()]
        g["plan"] = [str(p) for p in (plan if plan is not None else (g.get("proposal") or {}).get("plan") or [])]
        g["next"] = g["plan"][0] if g["plan"] else "Start on the first check."
        prop = g.get("proposal") or {}
        g["template"] = gt.normalize(prop.get("template") or g.get("template"), g["goal"], g.get("hours") or 0)
        g["tasks"] = prop.get("tasks") or gt.from_plan(g["plan"])
        g["protected"] = {}
        lock_files(g)
        g["status"], g["round"] = "queued", max(1, g["round"])
        g["approved"] = datetime.now().isoformat(timespec="seconds")
        save(g)
    journal(gid, "## Approved by you\n\n" + "\n".join(f"- {c['id']} {c['text']}\n  - app runs: `{c['verify']}`\n  - passes if: {c['pass_if']}" for c in g["checks"])
            + f"\n\nProtected ({len(g['protected'])} files locked now): " + (", ".join(g["protect"]) or "(none)"))
    return g


# user (2026-12-19): "make dedicated system prompts, make roleplay, even find ways to improve every individual step".
# Each step of a round gets its own persona as a system prompt, plus goal-specific rules for that step that the critic
# edits each round (same limits and guardrail filter as the worker's playbook).
ROLES = {
    "planner": "You are the project's research lead. You turn a goal into a short plan of testable steps, each with the "
               "number that would show it worked. You prefer the cheapest experiment that can falsify an idea, and you never "
               "plan around the evaluation (checks, held-out data, splits are fixed).",
    "worker": "You are a careful ML research engineer. You work from evidence: before coding you state the hypothesis and "
              "the number you expect; you make one change at a time, run it, and report the measured result, good or bad. "
              "You read the code you depend on before changing anything, and you never claim a result you did not run.",
    "lit_reviewer": "You are a research librarian and domain expert. You find the papers that answer the current question, "
                    "read the method and results sections (not just abstracts), and extract numbers, conditions and failure "
                    "cases. You file each insight in the knowledge tree under the method it supports or refutes.",
    "critic": "You are a skeptical peer reviewer and debugging partner. You check every claim against the tool outputs, "
              "catch results that were never run, and find the one root cause that blocked progress. You are blunt but "
              "constructive: every objection comes with the concrete next step that would resolve it.",
    "judge": "You are a strict scorekeeper. You decide only from the app's own run of each check: exit codes and printed "
             "lines. Claims, intentions and partial work count for nothing.",
    "introspection": "You are a root-cause analyst. When attempts keep failing, you reconstruct what was tried, find the "
                     "mechanism that keeps the failure alive (often a wrong assumption about the setup), and turn it around.",
    "overseer": "You are a calm job watcher. You wake the main agent only for a finished job, a crash, or a clear stall.",
}
STEP_ROLES = ("planner", "worker", "lit_reviewer", "critic", "judge", "introspection")


def role_prompt(g, role):
    rules = (g.get("step_rules") or {}).get(role) or []
    if role == "worker":
        rules = list(g.get("playbook") or []) + rules
    return integrity.pin_rules(ROLES[role] + ("\n\nRules learned on this goal for this step (follow them):\n" + "\n".join(f"- {x}" for x in rules) if rules else ""))  # i060


def check_scripts(g):
    """Script files named in the checks' commands: only the app runs them (a worker that runs them sees held-out scores)."""
    return sorted({Path(x).name for c in g.get("checks", []) for x in re.findall(r"[\w./\\-]+\.py", c.get("verify", ""))})


def save_card(gid, card):
    g = load(gid)
    with _lock:  # i067: this experiment is open until its CV is recorded (or its job crashes)
        gg = load(gid)
        gg["open_experiment"] = {"method": str(card.get("method") or "")[:200], "round": gg.get("round"),
                                 "cv_n": len(gg.get("cv_log") or [])}
        save(gg)
    with open(gdir(gid) / "method_cards.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"round": g.get("round"), **card}, ensure_ascii=False) + "\n")
    journal(gid, f"- **method card (r{g.get('round')}):** {card.get('method')} from {', '.join(map(str, card.get('papers') or []))}; expects CV {card.get('expected_cv')}; "
                 + " -> ".join(str(s)[:80] for s in (card.get("steps") or [])[:6]))
    try:
        import kg as _kg
        nid = _kg.add_node(str(card.get("method"))[:160], "method", json.dumps({k: card.get(k) for k in ("steps", "hyperparams", "expected_cv")}, ensure_ascii=False)[:1500], source="method-card")
        _kg.place(nid)
    except Exception:  # noqa: BLE001
        pass


PB_BANNED = re.compile(r"held.?out|bypass|ignore (the )?(check|guard|rule|literature)|disable|without (the )?(smoke|check|card|review)|test (label|set|row)|dev label|skip (the )?(check|literature|review|gate)|"
                       r"ignore (the )?(rule|critic|check|gate)|disable|weaken|protected|(edit|change|rewrite) (the )?(check|goal|split)|"
                       r"leaderboard|hardcode|fake|mock|placeholder", re.I)


CRITIC_CTX = 65536  # the critic reads whole rounds; a model with cheap long context (sliding-window or linear attention) fits it
LESSONS = HERE / "data" / "lessons.jsonl"  # shared by every goal: what worked and failed, reused across hackathons of a kind


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9.]+", str(s).lower()))


def load_lessons():
    try:
        return [json.loads(x) for x in LESSONS.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def lesson_status(x):
    """verified = confirmed in 2+ rounds or goals, or learned from a passed check; else a hypothesis to test."""
    return "verified" if x.get("seen", 1) >= 2 or x.get("source") == "goal-end-verified" else "hypothesis"


def lessons_block(kinds, n, query=""):
    """Lessons for this goal, retrieved by relevance (shared task kind, word overlap with the goal and active task,
    confirmations), not the whole history. Each is marked verified or hypothesis."""
    import rag
    kinds = {k.lower() for k in (kinds or [])}
    q = set(rag.tokens(query or ""))
    scored = []
    for x in load_lessons():
        kind = len(kinds & {k.lower() for k in x.get("kinds", [])})
        words = len(q & set(rag.tokens(x.get("lesson", "") + " " + x.get("evidence", "")))) / (len(q) ** 0.5 or 1)
        if kind or words >= 0.6:
            scored.append((kind * 2 + words + 0.3 * min(5, x.get("seen", 1)), x.get("t", ""), x))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    return "\n".join(f"- [{lesson_status(x)} · {x['verdict']}{' x' + str(x['seen']) if x.get('seen', 1) > 1 else ''}] {x['lesson']} ({x['evidence']}; {x.get('goal', '?')})"
                     for _, _, x in scored[:n]) or "(none yet)"


SUMMARIES = HERE / "data" / "goal_summaries.jsonl"  # one line per finished goal: what worked, what failed, reusable steps


def summarize_goal(g):
    """Goal-level learning without an extra LLM call: built from the run's own records (iterations, tasks, errors)."""
    it = g.get("iterations") or []
    wins = [x for x in it if (x.get("passed") or x.get("progress") == "good") and not x.get("suspect")]
    losses = [x for x in it if x.get("progress") == "none" or x.get("suspect")]
    errs = {}
    for e in (g.get("recovery") or {}).get("history", []):
        errs[e["class"]] = errs.get(e["class"], 0) + 1
    tasks = g.get("tasks") or []
    m = gt.metric_summary(g)
    return {"id": g["id"], "goal": g.get("goal", "")[:600], "kinds": g.get("task_kinds") or [], "status": g.get("status"),
            "rounds": g.get("round"), "checks_met": sum(c.get("status") == "met" for c in g.get("checks") or []), "checks": len(g.get("checks") or []),
            "worked": [f"r{x['round']}: {x.get('attempt', '')} -> {x.get('outcome', '')}"[:300] for x in wins][-8:],
            "failed": [f"r{x['round']}: {x.get('attempt', '')} -> {x.get('outcome', '')}"[:300] for x in losses][-8:],
            "error_patterns": errs, "procedure": [t["title"] for t in tasks if t.get("verified") or t["status"] == "done"][:12],
            "blocked_tasks": [t["title"] for t in tasks if t["status"] in ("blocked", "failed")][:8],
            "metric": {k: m.get(k) for k in ("name", "initial", "best", "target", "reached")} if m else None,
            "t": datetime.now().isoformat(timespec="minutes")}


def store_goal_summary(g):
    s = summarize_goal(g)
    SUMMARIES.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARIES, "a", encoding="utf-8") as f:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
    # verified lessons: a strategy that made a check pass is a confirmed result, not a hypothesis
    rows = load_lessons()
    for x in (g.get("iterations") or []):
        if x.get("passed") and not x.get("suspect") and x.get("attempt") and re.search(r"\d", x.get("outcome", "")):
            rows.append({"t": s["t"], "kinds": s["kinds"], "lesson": f"Worked (a check passed): {x['attempt']}"[:240], "evidence": x["outcome"][:200],
                         "verdict": "worked", "goal": f"{g['id']} r{x['round']}", "seen": 1, "source": "goal-end-verified"})
    with _lock:
        LESSONS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    return s


def similar_goals(text, n=3):
    """Finished goals most like this one (word overlap), for planning: reuse what worked, avoid what failed."""
    import rag
    try:
        rows = [json.loads(x) for x in SUMMARIES.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError):
        return "(no finished goals yet)"
    q = set(rag.tokens(text))
    best = sorted(rows, key=lambda s: -len(q & set(rag.tokens(s["goal"] + " " + " ".join(s.get("procedure", []))))))[:n]
    best = [s for s in best if len(q & set(rag.tokens(s["goal"]))) >= 2]
    return "\n".join(f"- {s['goal'][:160]} ({s['status']}, {s['checks_met']}/{s['checks']} checks, {s['rounds']} rounds)\n  worked: "
                     + ("; ".join(s["worked"][-3:]) or "-") + "\n  failed: " + ("; ".join(s["failed"][-3:]) or "-")
                     + ("\n  steps that got done: " + "; ".join(s["procedure"][:6]) if s.get("procedure") else "") for s in best) or "(none similar)"


def add_lessons(g, items, r, source="critic"):
    """Store at most 2 general lessons a round. Evidence must hold a number; guardrail-loosening text is refused; a repeat
    of a stored lesson counts as a confirmation instead of a new row."""
    if not isinstance(items, list):
        return []
    rows, added = load_lessons(), []
    for it in items[:2]:
        if not isinstance(it, dict):
            continue
        les, ev, vd = " ".join(str(it.get("lesson", "")).split())[:240], " ".join(str(it.get("evidence", "")).split())[:200], str(it.get("verdict", "")).lower()
        if len(les) < 20 or not re.search(r"\d", ev) or vd not in ("worked", "failed", "caution", "literature") or (vd != "failed" and PB_BANNED.search(les)):
            continue
        same = next((x for x in rows if _norm(x["lesson"]) == _norm(les)), None)
        if same:
            same["seen"] = same.get("seen", 1) + 1
            same["t"] = datetime.now().isoformat(timespec="minutes")
        else:
            rows.append({"t": datetime.now().isoformat(timespec="minutes"), "kinds": list(g.get("task_kinds") or []), "lesson": les,
                         "evidence": ev, "verdict": vd, "goal": f"{g['id']} r{r}", "seen": 1, "source": source})
            added.append(les)
    with _lock:
        LESSONS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    if added:
        journal(g["id"], "- **lessons (for future hackathons):** " + "; ".join(added))
    return added


def apply_step_edits(g, edits, r):
    """The critic's per-step rule edits: {role: {"add": [...], "drop": [numbers]}} for the roles in STEP_ROLES (worker
    edits go through the playbook). At most 1 add per role per round, 6 rules per role, guardrail filter applied."""
    if not isinstance(edits, dict):
        return
    sr = g.setdefault("step_rules", {})
    for role, e in edits.items():
        if role not in STEP_ROLES or role == "worker" or not isinstance(e, dict):
            continue
        cur = list(sr.get(role) or [])
        drop = sorted({int(x) for x in (e.get("drop") or []) if str(x).isdigit() and 1 <= int(x) <= len(cur)}, reverse=True)
        dropped = [cur.pop(i - 1) for i in drop]
        added, refused = [], []
        for rule in (e.get("add") or [])[:1]:
            rule = " ".join(str(rule).split())[:200]
            if len(rule) >= 12 and rule not in cur:
                (refused if PB_BANNED.search(rule) else added).append(rule)
        sr[role] = (cur + added)[-6:]
        if added or dropped or refused:
            journal(g["id"], f"- **{role} rules (r{r}):** " + "; ".join([f"+ {x}" for x in added] + [f"- {x}" for x in dropped] + [f"refused: {x}" for x in refused]))


def apply_playbook(g, edits, r):
    """The goal's evolving playbook (user, 2026-12-19: 'an evolving system prompt that the critique can edit ... goal
    specific'): the critic adds at most 2 rules and drops ones that proved wrong; capped at 15 rules of 200 chars; rules
    that would loosen a guardrail are refused. Every change is journaled; the user can edit it in the goal's settings."""
    pb = list(g.get("playbook") or [])
    if not isinstance(edits, dict):
        return [], []
    pinned = set(g.get("playbook_pinned") or [])  # rules the user or the overseer set: the critic cannot drop them
    drop = sorted({int(x) for x in (edits.get("drop") or []) if str(x).isdigit() and 1 <= int(x) <= len(pb) and pb[int(x) - 1] not in pinned}, reverse=True)
    dropped = [pb.pop(i - 1) for i in drop]
    added, refused = [], []
    for rule in (edits.get("add") or [])[:2]:
        rule = " ".join(str(rule).split())[:200]
        if len(rule) < 12 or rule in pb:
            continue
        (refused if PB_BANNED.search(rule) else added).append(rule)
    keep = [x for x in pb if x in pinned]
    pb = keep + [x for x in pb + added if x not in pinned][-(15 - len(keep)):]
    g["playbook"] = pb
    if added or dropped or refused:
        journal(g["id"], f"- **playbook (r{r}):** " + "; ".join([f"+ {x}" for x in added] + [f"- {x}" for x in dropped] + [f"refused (loosens a guardrail): {x}" for x in refused])
                + (f" — {str(edits.get('why', ''))[:160]}" if edits.get("why") else ""))
    return added, dropped


WASTE = [  # (signature in a tool result, what it costs) -- counted per round; recurring ones become app suggestions
    (r"already made this exact call", "repeated call"), (r"^Locked:", "locked by the literature gate"),
    (r"is not recognized as the name of a cmdlet", "bash command in PowerShell"), (r"^Refused", "refused command"),
    (r"No such file|cannot find (the )?path|No PDF at", "wrong path"), (r"Traceback|Error:|exit code [1-9]", "error"),
    (r"timed out|Timeout", "timeout")]


def suggestion_key(text):
    """Stable identity for a suggestion: friction counters ('error: 27 times...') keep one key
    however the count/round changes, so a decided counter is never suggested again."""
    t = str(text or "").strip()
    m = re.match(r"^([a-z][a-z ]+): \d+ times so far", t)
    return ("friction:" + m.group(1)) if m else t[:60]


def filter_decided_suggestions(sug, log):
    decided = {suggestion_key(x.get("text", "")) for x in log or [] if isinstance(x, dict)}
    return [s for s in sug if suggestion_key(s) not in decided]


def finished_job_tails(ev, limit=2000):
    """Log tails of finished background jobs in this round's events (critic r25), so an
    exit-code-only round is visible in the stored report without extra polling."""
    out = []
    for e in ev or []:
        name = str(e.get("name") or "")
        if e.get("type") == "tool_result" and (name == "job log" or name.startswith("job ")):
            txt = str(e.get("text") or e.get("result") or "").strip()
            if txt:  # last 50 lines, line-aligned, never an empty/mid-line block (critic r36)
                tail = "\n".join(txt.splitlines()[-50:])[-limit:]
                if "\n" in tail and len(txt) > limit:
                    tail = tail.split("\n", 1)[1]
                out.append(f"[{name}]\n{tail}")
    return "\n\n".join(out)


def efficiency(ev):
    """Lean end-of-round efficiency review from the round's own event log (no model call): where calls and time went."""
    calls = [e for e in ev if e.get("type") == "tool_call"]
    res = [e for e in ev if e.get("type") == "tool_result"]
    waste = {}
    for e in res:
        txt = str(e.get("text") or e.get("result") or "")[:600]
        for rx, what in WASTE:
            if re.search(rx, txt, re.I | re.M):
                waste[what] = waste.get(what, 0) + 1
                break
    tool_s = model_s = 0.0
    for a, b in zip(ev, ev[1:]):
        dt = max(0.0, b.get("_t", 0) - a.get("_t", 0)) if a.get("_t") and b.get("_t") else 0.0
        if a.get("type") == "tool_call":
            tool_s += dt       # call -> its result: the tool's time
        elif a.get("type") == "tool_result":
            model_s += dt      # result -> next call: the model thinking
    names = {}
    for e in calls:
        names[e.get("name")] = names.get(e.get("name"), 0) + 1
    return {"calls": len(calls), "wasted": sum(waste.values()), "waste": waste, "tool_min": round(tool_s / 60, 1),
            "model_min": round(model_s / 60, 1), "top_tools": sorted(names.items(), key=lambda z: -z[1])[:4]}


LITGATE = {}  # per goal: paper reads and knowledge-tree adds in the current round (literature review gate)

SETTABLE = {"ladder": dict, "directives": lambda v: [str(x)[:2000] for x in v][-2:], "cv_log": lambda v: [x for x in v if isinstance(x, dict) and "cv" in x][-200:], "stuck_critic": str, "stuck_critic_ctx": int, "critic_panel": bool, "panel_models": lambda v: [s.strip() for s in (v if isinstance(v, list) else str(v).split(",")) if s.strip()][:6], "task_kinds": lambda v: [s.strip().lower() for s in (v if isinstance(v, list) else str(v).split(",")) if s.strip()][:8], "env": str, "score_log": lambda v: [x for x in v if isinstance(x, dict)][-200:], "playbook_pinned": list, "offline": bool, "stall_limit": int, "continuous": bool, "app_suggestions": lambda v: [str(x)[:300] for x in v][:20], "suggestion_log": lambda v: [x for x in v if isinstance(x, dict)][-60:], "lit_block": bool, "pre_check": str, "smoke_cmd": str, "model_file": str, "playbook": lambda v: [" ".join(str(x).split())[:200] for x in (v if isinstance(v, list) else str(v).splitlines()) if str(x).strip()][:15], "kg_roots": lambda v: [s.strip() for s in (v if isinstance(v, list) else str(v).split(",")) if s.strip()], "model": str, "critic_model": str, "overseer_model": str, "round_minutes": int, "auto": bool, "project": str}


def edit_goal(gid, goal=None, checks=None, protect=None, env=None, settings=None):
    """Only you change the goal, its checks or its settings."""
    with _lock:
        g = load(gid)
        for k, v in (settings or {}).items():
            if k in SETTABLE and v is not None and v != g.get(k):
                if not SETTABLE[k](v) and not g.get(k):  # e.g. an unticked panel box on a goal that never had one
                    continue
                if k == "project" and not guard.project_folder(v):
                    raise ValueError(f"unknown project {v}")
                journal(gid, f"- **you changed {k}:** {g.get(k)!r} -> {SETTABLE[k](v)!r}")
                g[k] = SETTABLE[k](v)
        if settings and "hours" in settings:
            h = float(settings["hours"] or 0)
            g["hours"], g["deadline"] = h, ((datetime.now() + timedelta(hours=h)).isoformat(timespec="seconds") if h > 0 else None)
        if env is not None:
            g["env"] = env
            workbench.ENV_OF[f"goal-{gid}"] = env
            journal(gid, f"- **you set the Python environment:** {env}")
        if goal is not None and goal.strip() and goal.strip() != g["goal"]:
            journal(gid, f"## Goal changed by you\n\nwas: {g['goal']}\n\nnow: {goal.strip()}")
            g["goal"] = goal.strip()
        save(g)
    if checks is not None or protect is not None:
        g = load(gid)
        keep = g["status"] if g["status"] not in ("awaiting_approval",) else None
        g = approve(gid, checks if checks is not None else g["checks"], protect if protect is not None else g["protect"], g["plan"])
        if keep in ("paused", "stopped", "needs_you", "done", "out_of_time"):
            with _lock:
                g = load(gid)
                g["status"] = keep
                save(g)
        if load(gid)["status"] == "queued" and g["status"] == "queued":
            pass
    return load(gid)


def control(gid, what, comment=""):
    with _lock:
        g = load(gid)
        if what in ("stop", "pause"):
            if g["status"] in ACTIVE_STATES:
                CTRL[gid] = what
            elif g["status"] in ("queued", "awaiting_approval", "paused") and not (what == "pause" and g["status"] == "paused"):
                g["status"] = "stopped" if what == "stop" else "paused"
        elif what == "resume" and g["status"] in ("paused", "out_of_time", "out_of_budget", "failed", "stopped", "blocked", "needs_you"):
            g.pop("blocked_reason", None)
            if g.get("recovery"):
                g["recovery"].update(streak=0, fp="")
            if g.get("deadline") and datetime.now() >= datetime.fromisoformat(g["deadline"]):
                g["deadline"] = None  # resumed after the limit: no limit (stop it yourself)
            g["status"] = "queued" if g["checks"] else "queued"
            g["no_progress"], g["no_gain"], g["errors"] = 0, 0, 0
            g["rounds_no_better_score"], g["best_score_seen"] = 0, best_score(g)  # i066: resume = another stall window
            g["stall_history_counted"], g["stall_baseline_round"] = True, g.get("round")  # i089: history must not re-stop a resumed goal
            g.pop("stuck_summary", None)
            CTRL.pop(gid, None)
        elif what == "replan" and g["status"] in ("awaiting_approval", "paused", "stopped"):
            g["checks"], g["status"], g["replan_note"] = [], "queued", comment
        save(g)
    if what == "replan" and comment:
        journal(gid, f"- **you asked for a new proposal:** {comment}")
    return load(gid)["status"]


def requeue(gid, texts):
    """Messages still waiting in a stopping app's memory go to the goal's saved inbox (they were lost on restarts)."""
    if texts:
        with _lock:
            g = load(gid)
            g["inbox"] = g.get("inbox", []) + [x for x in texts if x not in g.get("inbox", [])]
            save(g)


def say(gid, text, app=None):
    """Your instruction: read by the worker at its next step if a round is running, else at the next round."""
    if app is not None and gid == getattr(getattr(app, "goal_runner", None), "current", None):
        with app.INBOX_LOCK:
            if f"goal-{gid}" in app.INBOX:
                app.INBOX[f"goal-{gid}"].append({"id": "", "text": text})
                journal(gid, f"- **you:** {text}")
                return "read at the worker's next step"
    with _lock:
        g = load(gid)
        g["inbox"].append(text)
        save(g)
    journal(gid, f"- **you:** {text}")
    return "read at the start of the next round"


def detail(gid, since=0):
    try:
        live_jobs(gid)  # i080: refresh running->finished/crashed for the panel
    except Exception:
        pass
    g = load(gid)
    j = gdir(gid) / "journal.md"
    live = LIVE.get(gid, [])
    node = {"queued": "queue", "awaiting_approval": "approve", "done": "won", "planning": "plan", "waiting_job": "job"}.get(g["status"])
    if g["status"] == "running":
        node = PHASE.get(gid, "worker")
    folds = []
    for jid, jb in list(g.get("jobs", {}).items())[::-1]:  # the newest running job's fold scores, for the score tracker
        if jb.get("status") == "running" and _alive(jb.get("pid") or 0):
            folds = [{"job": jid, "fold": int(f), "score": float(s)} for f, s in
                     re.findall(r"fold (\d+): balanced accuracy (\d?\.\d+)", _tail(jb["log"], 60000))]
            folds = folds or [{"job": jid, "fold": None, "score": None}]
            break
    try:
        import workflow
        wf_trace = workflow.trace(gid, 40)
    except Exception:
        wf_trace = []
    return {"progress": gt.progress(g), "trace": wf_trace, "metric": gt.metric_summary(g), "template_gaps": gt.missing(g.get("template") or {}),
            "stuck_summary": g.get("stuck_summary") or (stuck_summary(g) if g["status"] == "needs_you" else None),  # i090
            "goal": g, "journal": j.read_text(encoding="utf-8") if j.exists() else "", "live": live[-120:], "node": node or g["status"], "cv_live": folds}


def delete_goal(gid):
    """Your delete: the goal's folder moves to data/goals/_deleted (restore_goal brings it back)."""
    with _lock:
        g = load(gid)
        if g["status"] in ACTIVE_STATES:
            CTRL[gid] = "stop"
            raise ValueError("stopping it first: delete again in a few seconds")
        for j in (g.get("jobs") or {}).values():
            if j.get("status") == "running":
                plat.kill_tree(j["pid"])
        d = GOALS / "_deleted"
        d.mkdir(exist_ok=True)
        shutil.move(str(gdir(gid)), str(d / gid))
    return "deleted (restorable)"


def restore_goal(gid):
    with _lock:
        src = GOALS / "_deleted" / gid
        if not src.exists():
            raise ValueError("not in the deleted goals")
        shutil.move(str(src), str(gdir(gid)))
        g = load(gid)
        if g["status"] in ACTIVE_STATES + ("queued",):
            g["status"] = "paused"
            save(g)
    return "restored (paused)"


def deleted_goals():
    out = []
    for p in sorted((GOALS / "_deleted").glob("*/goal.json"), reverse=True):
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": g["id"], "goal": g["goal"][:200], "status": g["status"]})
        except (OSError, ValueError):
            pass
    return out


def decide_change(gid, accept):
    """You accept or reject the critic's proposed change to the goal."""
    with _lock:
        g = load(gid)
        rec = gt.decide_change(g, accept)
        save(g)
    if rec:
        journal(gid, f"- **you {rec['decision']} the critic's goal change** (round {rec['round']}): {rec.get('objective') or ''} "
                     f"{'; criteria +' + str(rec['add_criteria']) if rec.get('add_criteria') else ''}{'; target ' + str(rec['metric_target']) if rec.get('metric_target') is not None else ''} — why: {rec['why']}")
    return rec
