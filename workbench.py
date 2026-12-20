"""The agents' workbench: a real Python environment, a Python session that keeps its variables between calls (like a
notebook), and a terminal that keeps its state (current folder, variables) between commands.

Why: Python is not on this PC's PATH (only the Microsoft Store stub), so commands like `python train.py` failed and the
agent gave up with "ready to execute when a Python environment is available". Now every command, job and check runs
with a Python environment on PATH:
- the project's own environment if it has one at its root (.venv / venv / env), else
- one the app makes in the project (<project>/.venv, with uv from the real Python in ~/.local/python).
Environments the app made can take installs. Installing into an environment the app did not make (it may belong to
other work, such as a training setup) needs your approval, and is refused in unattended goal runs; the agent can make
its own environment with python_env instead.
"""
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import guard
import platform_util as plat

HERE = Path(__file__).resolve().parent
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MARK = "made_by_research_bridge"
SESS = {}  # (key, kind) -> Shell | Repl
ENV_OF = {}  # session key -> chosen env folder
_lock = threading.Lock()
INSTALL = re.compile(r"(?i)\b(pip3?|uv)\s+(install|uninstall|add|remove|sync)\b|-m\s+pip\b|\bconda\s+(install|remove|create)\b|%pip\b")
PY_DANGER = re.compile(r"(?i)shutil\.rmtree|os\.remove|os\.unlink|\.unlink\(|os\.rmdir|\.rmdir\(|send2trash|git\s+(push|reset|clean)|format\s+[a-z]:")


def base_python():
    """A real Python (not the Store stub) to build environments from."""
    exe = "python.exe" if plat.IS_WIN else "bin/python3"
    for base in (Path.home() / ".local" / "python", Path.home() / ".python"):
        for p in sorted(base.glob("cpython-3.1*/" + exe), reverse=True):
            return str(p)
    if not plat.IS_WIN:  # macOS/Linux: the system or Homebrew Python is a real one
        for name in ("python3.12", "python3.11", "python3.13", "python3"):
            if shutil.which(name):
                return shutil.which(name)
    return ""


def uv_exe():
    return shutil.which("uv") or ""


def envs(folder):
    """Python environments in the project: its root and one level down. [(rel name, env dir, made by app)]"""
    out = []
    if not folder:
        return out
    root = Path(folder)
    cands = [root / n for n in (".venv", "venv", "env", ".env")]
    try:
        cands += [p for d in root.iterdir() if d.is_dir() and not d.name.startswith((".git", "node_modules"))
                  for p in d.iterdir() if p.is_dir() and p.name.startswith((".venv", "venv", "env"))]
        cands += [p for p in (root / ".venvs").iterdir() if p.is_dir()] if (root / ".venvs").is_dir() else []
    except OSError:
        pass
    seen = set()
    for c in cands:
        if plat.is_venv(c) and c.resolve() not in seen:
            seen.add(c.resolve())
            out.append((str(c.relative_to(root)), str(c), (c / MARK).exists()))
    return out


BASE_KIT = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "tqdm", "requests", "pyarrow", "pytest"]


def make_env(folder, name=".venv", packages=()):
    root = Path(folder)
    d = root / name if name == ".venv" else root / ".venvs" / re.sub(r"[^\w.-]", "", name)
    if plat.is_venv(d):
        return str(d), "exists"
    uv, py = uv_exe(), base_python()
    if uv:
        r = subprocess.run([uv, "venv", "--seed", "-q"] + (["-p", py] if py else []) + [str(d)], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=300)
    elif py:
        r = subprocess.run([py, "-m", "venv", str(d)], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=300)
    else:
        return "", "no Python found to build an environment from"
    if r.returncode or not plat.is_venv(d):
        return "", (r.stdout + r.stderr)[-800:]
    (d / MARK).write_text("This environment was made by the Local Research Bridge; its agents may install packages here.\n", encoding="utf-8")
    msg = "made"
    packages = list(BASE_KIT) + [x for x in packages if x not in BASE_KIT]  # the usual data tools, so code can run at once
    if packages:
        r = subprocess.run(([uv, "pip", "install", "-p", str(plat.venv_python(d))] if uv else [str(plat.venv_python(d)), "-m", "pip", "install"]) + list(packages),
                           capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=1800)
        msg += "; install " + ("ok" if r.returncode == 0 else "failed: " + (r.stdout + r.stderr)[-600:])
    return str(d), msg


def env_for(key, folder):
    """The environment a session uses: its chosen one, else the project's root env, else a new one the app makes."""
    if key in ENV_OF and plat.is_venv(ENV_OF[key]):
        return ENV_OF[key]
    if not folder:
        return ""
    es = envs(folder)
    root = [e for e in es if "\\" not in e[0] and "/" not in e[0]]
    gpu = [e for e in es if has_torch(e[1])]  # one level down: prefer an environment that can use the GPU
    if root:
        ENV_OF[key] = root[0][1]
    elif gpu or es:
        ENV_OF[key] = (gpu or es)[0][1]
    else:
        d, _ = make_env(folder)
        if d:
            ENV_OF[key] = d
    return ENV_OF.get(key, "")


def has_torch(env):
    return bool(env) and (plat.site_packages(env) / "torch").is_dir()


def torch_info(env):
    """torch version and its CUDA build, read from the files (no import, so it is instant)."""
    v = plat.site_packages(env or ".") / "torch" / "version.py"
    try:
        t = v.read_text(encoding="utf-8")
    except OSError:
        return ""
    ver = re.search(r"__version__\s*=\s*'([^']+)'", t)
    cuda = re.search(r"cuda(?:_version)?\s*(?::\s*\S+)?\s*=\s*'([^']+)'", t)
    return f"torch {ver.group(1) if ver else '?'}" + (f" with CUDA {cuda.group(1)}" if cuda else " (CPU only)")


def _smi(q):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW).stdout
        return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def hardware(folder=None, env=None, ollama="http://127.0.0.1:11434"):
    """What this PC has and what is free right now."""
    import platform
    import psutil
    lines = []
    for name, total, used, free, util, temp in _smi("gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"):
        lines.append(f"GPU: {name}, {int(total) / 1024:.1f} GB VRAM: {int(used) / 1024:.1f} GB used, {int(free) / 1024:.1f} GB free; {util}% busy, {temp} C")
    apps = [x for x in _smi("compute-apps=pid,process_name,used_memory") if len(x) == 3 and x[2].isdigit()]
    if apps:
        lines.append("  on the GPU now: " + "; ".join(f"{Path(n).name} (pid {pid}) {int(m) / 1024:.1f} GB" for pid, n, m in apps if m.isdigit()))
    try:
        import urllib.request
        ps = json.loads(urllib.request.urlopen(ollama + "/api/ps", timeout=5).read())["models"]
        if ps:
            lines.append("  Ollama models loaded: " + "; ".join(f"{m['name']} {m.get('size_vram', 0) / 2**30:.1f} GB on GPU" + (f" + {(m['size'] - m.get('size_vram', 0)) / 2**30:.1f} GB in RAM" if m['size'] > m.get('size_vram', 0) else "") for m in ps))
    except Exception:
        pass
    vm = psutil.virtual_memory()
    lines.append(f"CPU: {platform.processor() or 'x86-64'}, {psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads, {psutil.cpu_percent(interval=0.5):.0f}% busy")
    lines.append(f"RAM: {vm.total / 2**30:.0f} GB, {vm.available / 2**30:.1f} GB free")
    if folder:
        du = shutil.disk_usage(folder)
        lines.append(f"Disk ({Path(folder).anchor}): {du.free / 2**30:.0f} GB free of {du.total / 2**30:.0f} GB")
    if env:
        lines.append(f"Python environment: {env} ({torch_info(env) or 'no torch'})")
    return "\n".join(lines)


_HW = {}


def brief(opts, ollama="http://127.0.0.1:11434"):
    """A few lines for the system prompt: the machine, the environment, how to use them well."""
    folder = guard.project_folder(opts.get("project"))
    key = opts.get("_session") or "default"
    env = env_for(key, folder) if folder else ""
    if time.time() - _HW.get("t", 0) > 600:
        import psutil
        g = _smi("gpu=name,memory.total")
        _HW.update(t=time.time(), gpu=(f"{g[0][0]} with {int(g[0][1]) / 1024:.0f} GB VRAM (CUDA)" if g else "no NVIDIA GPU"),
                   cores=psutil.cpu_count(logical=False), ram=psutil.virtual_memory().total / 2**30)
    ti = torch_info(env) if env else ""
    return (f"MACHINE: {_HW['gpu']}; {_HW['cores']} CPU cores; {_HW['ram']:.0f} GB RAM. Call the hardware tool for what is free right now.\n"
            f"PYTHON: {env or '(choose a project)'}" + (f" ({ti})" if ti else "") + " is on PATH for run_command, terminal and python.\n"
            "Use the hardware well: torch code should use device='cuda' when torch.cuda.is_available(); CPU work should use all "
            f"cores (n_jobs=-1, DataLoader num_workers up to {min(8, _HW['cores'] or 8)}); batch work instead of loops. Your own model holds most of "
            "the VRAM while you work: check free VRAM (hardware tool) before GPU work, keep GPU tests small, and in goal runs put "
            "GPU training in start_job + wait_job (that unloads your model so the job gets the GPU).\n"
            "HONESTY: never write mock, simulated, dummy or random data/results and present them as real. If data, a model or a "
            "package is missing, find it in the project, install it into an environment you made, or say plainly what is missing.")


def made_by_app(env):
    return bool(env) and Path(env, MARK).exists()


OFFLINE = False  # set by a goal run with offline=True


def env_vars(env):
    e = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    e.setdefault("HF_HUB_DISABLE_XET", "1")  # Hugging Face downloads stall on Xet on this machine; plain HTTP resumes
    e.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if OFFLINE:  # no network (user, 2026-12-19): load models from the local cache only, never wait on a download
        e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if env:
        e["VIRTUAL_ENV"] = env
        e["PATH"] = str(plat.venv_bin(env)) + os.pathsep + e.get("PATH", "")
    e.pop("PYTHONHOME", None)
    return e


def install_refusal(text, env, opts):
    """None if fine; else why an install must be approved/refused."""
    if INSTALL.search(text or "") and not made_by_app(env):
        return (f"This installs packages into {env or 'the system Python'}, which the app did not make (it may belong to other work). "
                "Use python_env with action 'create' to make your own environment, then 'use' it, and install there.")
    return None


FAKE = [  # added code that fakes results instead of computing them (tests are exempt)
    (r"(?i)\bmock(ed|ing)?\b[^\n]{0,40}\b(data|dataset|training|results?|metrics?|implementation|evaluation|model)", "mock data or a mock implementation"),
    (r"(?i)\bsimulat(e|ed|es|ing)\b[^\n]{0,40}\b(training|results?|metrics?|loading|evaluation|progress|data|gpu|model|analysis|processing)", "simulated training/results"),
    (r"(?i)dummy_?(response|data|results?|scores?)", "dummy responses or results"),
    (r"(?i)\b(loss|acc\w*|score|f1|auc)\w*\s*=\s*max\(|1\.0\s*-\s*\(?\s*epoch", "a metric computed from the epoch number, not from data"),
    (r"np\.random\.(randn|rand|random|randint)\(|torch\.randn\(", "random numbers used as data"),
    (r"(?i)for demonstration purposes|in (a )?real (scenario|implementation)", "a stand-in 'for demonstration'"),
]


def fake_results(new, old, path):
    p = Path(path)
    if p.name.startswith(("test_", "conftest")) or "tests" in p.parts or p.suffix.lower() not in (".py", ".ipynb", ".r", ".js", ".ts"):
        return []
    added = "\n".join(set((new or "").splitlines()) - set((old or "").splitlines()))
    return sorted({what for pat, what in FAKE if re.search(pat, added)})


SECRET = re.compile(r"\b(sk-(or-v1-|proj-|ant-)?[A-Za-z0-9_-]{24,}|gsk_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|xox[bp]-[A-Za-z0-9-]{20,})")


# ------------------------------------------------------------------ persistent processes
class _Proc:
    def __init__(self, argv, cwd, env):
        self.p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  **plat.popen_group_kwargs())
        self.q = queue.Queue()
        self.busy = False
        self.used = time.time()
        self.buf = ""
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in iter(self.p.stdout.readline, b""):
            self.q.put(raw.decode("utf-8", "replace"))
        self.q.put(None)

    def collect(self, sentinel, timeout):
        """Read output until the sentinel line or the timeout. Returns (text, finished, status)."""
        end = time.time() + timeout
        out = []
        while time.time() < end:
            try:
                line = self.q.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                self.busy = False
                return "".join(out) + "\n[the session ended]", True, "ended"
            if line.startswith(sentinel):
                self.busy = False
                return "".join(out), True, line[len(sentinel):].strip()
            out.append(line)
        return "".join(out), False, ""

    def alive(self):
        return self.p.poll() is None

    def kill(self):
        plat.kill_tree(self.p.pid)



def ps_compat(cmd):
    """Models write bash-style `A && B` / `A || B`; Windows PowerShell 5.1 rejects both. Rewrite them, outside quotes,
    to `A; if ($?) { B }` / `A; if (-not $?) { B }`."""
    parts, ops, cur, q, i = [], [], "", None, 0
    while i < len(cmd):
        c = cmd[i]
        if q:
            q = None if c == q else q
        elif c in "'\"":
            q = c
        elif cmd.startswith("&&", i) or cmd.startswith("||", i):
            parts.append(cur); ops.append(cmd[i:i + 2]); cur = ""; i += 2
            continue
        cur += c
        i += 1
    parts.append(cur)
    if not ops:
        return cmd
    out = parts[-1].strip()
    for part, op in zip(reversed(parts[:-1]), reversed(ops)):
        out = f"{part.strip()}; if ({'$?' if op == '&&' else '-not $?'}) {{ {out} }}"
    return out


class BashShell(_Proc):
    """A bash (macOS/Linux) that keeps its folder and variables between commands."""
    def __init__(self, cwd, env):
        super().__init__([shutil.which("bash") or "/bin/sh", "--noprofile", "--norc", "-s"], cwd, env)
        self.sent = "__BRIDGE_DONE_" + uuid.uuid4().hex[:8] + "__"
        self.dir = HERE / "data" / "terminal"
        self.dir.mkdir(parents=True, exist_ok=True)

    def run(self, cmd, timeout):
        if not self.busy:
            sh = self.dir / f"cmd_{self.p.pid}.sh"
            sh.write_text(cmd + "\n", encoding="utf-8")
            line = f". '{sh}' 2>&1 </dev/null; echo \"\n{self.sent} $? $(pwd)\"\n"
            self.p.stdin.write(line.encode("utf-8"))
            self.p.stdin.flush()
            self.busy = True
        self.used = time.time()
        return self.collect(self.sent, timeout)


class Shell(_Proc):
    """A PowerShell that keeps its folder and variables between commands (bash on macOS/Linux)."""
    def __new__(cls, cwd, env):
        if not plat.IS_WIN:
            return BashShell(cwd, env)
        return super().__new__(cls)

    def __init__(self, cwd, env):
        super().__init__(["powershell", "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", "-"], cwd, env)
        self.sent = "__BRIDGE_DONE_" + uuid.uuid4().hex[:8] + "__"
        self.dir = HERE / "data" / "terminal"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.p.stdin.write(b"[Console]::OutputEncoding = [Text.Encoding]::UTF8; $ProgressPreference = 'SilentlyContinue'\n")
        self.p.stdin.flush()

    def run(self, cmd, timeout):
        if not self.busy:
            ps1 = self.dir / f"cmd_{self.p.pid}.ps1"
            ps1.write_text(ps_compat(cmd), encoding="utf-8-sig")
            line = (f"$global:LASTEXITCODE = 0; $__e = $null; try {{ . '{ps1}' 2>&1 | Out-String -Stream -Width 300 }} "
                    f"catch {{ $__e = $_; Write-Output ($_ | Out-String) }} finally {{ Write-Output \"{self.sent} $(if ($__e) {{ 1 }} else {{ $global:LASTEXITCODE }}) $((Get-Location).Path)\" }}\n")
            self.p.stdin.write(line.encode("utf-8"))
            self.p.stdin.flush()
            self.busy = True
        self.used = time.time()
        return self.collect(self.sent, timeout)


REPL_SRC = r'''
import ast, json, os, sys, traceback
sys.path[0] = os.getcwd()
G = {"__name__": "__main__"}
SENT = sys.argv[1]
for line in sys.stdin:
    try:
        code = json.loads(line)["code"]
    except Exception:
        continue
    status = "ok"
    try:
        tree = ast.parse(code, "<agent>", "exec")
        last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, "<agent>", "exec"), G)
        if last is not None:
            v = eval(compile(last, "<agent>", "eval"), G)
            if v is not None:
                print(repr(v)[:20000])
    except SystemExit as e:
        print("SystemExit", e.code)
    except BaseException:
        traceback.print_exc()
        status = "error"
    sys.stdout.flush(); sys.stderr.flush()
    print("\n" + SENT + " " + status, flush=True)
'''


class Repl(_Proc):
    """A Python session (the project's environment) that keeps variables between calls, like a notebook."""
    def __init__(self, cwd, env):
        src = HERE / "data" / "terminal" / "repl.py"
        src.parent.mkdir(parents=True, exist_ok=True)
        if not src.exists() or src.read_text(encoding="utf-8") != REPL_SRC:
            src.write_text(REPL_SRC, encoding="utf-8")
        self.sent = "__BRIDGE_PY_" + uuid.uuid4().hex[:8] + "__"
        py = str(plat.venv_python(env)) if env else base_python()
        super().__init__([py, "-u", str(src), self.sent], cwd, env_vars(env))

    def run(self, code, timeout):
        if not self.busy:
            self.p.stdin.write((json.dumps({"code": code}) + "\n").encode("utf-8"))
            self.p.stdin.flush()
            self.busy = True
        self.used = time.time()
        return self.collect(self.sent, timeout)


def _session(key, kind, cwd, env):
    with _lock:
        s = SESS.get((key, kind))
        if s and (not s.alive() or getattr(s, "env", None) != env):
            s.kill()
            s = None
        if not s:
            s = Shell(cwd, env_vars(env)) if kind == "terminal" else Repl(cwd, env)
            s.env = env
            SESS[(key, kind)] = s
        return s


def restart(key, kind):
    with _lock:
        s = SESS.pop((key, kind), None)
    if s:
        s.kill()



def kill_all():
    """Before the app exits: stop every terminal and Python session, with what they run (nothing is left orphaned)."""
    for s in list(SESS.values()):
        try:
            s.kill()
        except Exception:
            pass


def reaper():
    while True:
        time.sleep(300)
        with _lock:
            old = [k for k, s in SESS.items() if time.time() - s.used > 3 * 3600 and not s.busy]
            dead = [SESS.pop(k) for k in old]
        for s in dead:
            s.kill()


threading.Thread(target=reaper, daemon=True).start()

TOOLS = [
    {"type": "function", "function": {"name": "fetch_data", "description": "Download data into the project: a URL (file or .zip, unzipped), a Hugging Face dataset or model ('hf:owner/name', 'hf-model:owner/name'), or a Kaggle dataset/competition ('kaggle:owner/dataset', 'kaggle-comp:name'; uses the user's Kaggle login). Saved under dest (a folder in the project, default data/). Public sources only; shadow libraries are refused.",
     "parameters": {"type": "object", "properties": {"source": {"type": "string"}, "dest": {"type": "string", "description": "project-relative folder, default data/<name>"}, "files": {"type": "array", "items": {"type": "string"}, "description": "hf only: file patterns to fetch, e.g. ['*.parquet']"}}, "required": ["source"]}}},
    {"type": "function", "function": {"name": "hardware", "description": "What this PC has and what is free right now: GPU (VRAM used/free, what runs on it), Ollama models loaded, CPU cores and load, RAM, disk, and your Python environment (torch/CUDA). Call it before GPU or memory-heavy work.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "terminal", "description": "Run a command in your own PowerShell terminal in the project folder. It KEEPS STATE between calls (current folder, variables), and the project's Python environment is on PATH (python, pip). Returns the output, the exit code and the folder. If the command is still running at the timeout, call terminal again with command '' to read more.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer", "description": "default 300"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "python", "description": "Run Python code in your own Python session (the project's environment, started in the project folder). Variables, imports and loaded data STAY between calls, like a notebook; the value of the last line is printed. Use it to explore data, test functions, compute numbers. If still running at the timeout, call again with code '' to read more.",
     "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "timeout_s": {"type": "integer", "description": "default 300"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "python_env", "description": "Python environments of the project. action 'list': show them (and which one you use); 'create': make a new one you may install into (name, optional packages); 'use': switch your terminal and python session to one (name from list); 'restart': restart your python session or terminal (name 'python' or 'terminal').",
     "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["list", "create", "use", "restart"]}, "name": {"type": "string"}, "packages": {"type": "array", "items": {"type": "string"}}}, "required": ["action"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def run_tool(name, a, opts, needs_ok, ask_approval, emit):
    folder = guard.project_folder(opts.get("project"))
    if not folder:
        return "Choose a project first (footer): the terminal and Python session run in its folder."
    key = opts.get("_session") or "default"
    if name == "hardware":
        return hardware(folder, env_for(key, folder))
    if name == "fetch_data":
        return fetch_data(a, folder, env_for(key, folder))
    if name == "python_env":
        act = a.get("action", "list")
        if act == "list":
            cur = env_for(key, folder)
            rows = [f"- {n}{' (made by the app: installs allowed)' if m else ' (not made by the app: installs need approval)'}{'  <- in use' if d == cur else ''}" for n, d, m in envs(folder)]
            return "Environments in " + folder + ":\n" + ("\n".join(rows) or "(none)")
        if act == "create":
            d, msg = make_env(folder, a.get("name") or "agent", a.get("packages") or [])
            if d:
                ENV_OF[key] = d
                restart(key, "terminal")
                restart(key, "python")
            return (f"Environment {d}: {msg}. It is now in use." if d else "Could not make it: " + msg)
        if act == "use":
            m = [e for e in envs(folder) if e[0] == a.get("name") or Path(e[1]).name == a.get("name")]
            if not m:
                return "No such environment; call python_env with action 'list'."
            ENV_OF[key] = m[0][1]
            restart(key, "terminal")
            restart(key, "python")
            return f"Now using {m[0][1]}."
        if act == "restart":
            restart(key, "python" if a.get("name") == "python" else "terminal")
            return "Restarted (its variables are gone)."
        return "unknown action"
    text = a.get("command") if name == "terminal" else a.get("code")
    text = text or ""
    env = env_for(key, folder)
    if text.strip():
        ok, why = guard.command_ok(text)
        if not ok:
            return "Refused: " + why
        why = install_refusal(text, env, opts)
        danger = name == "python" and PY_DANGER.search(text)
        risky = bool(why) or (needs_ok(opts, "command", text) if name == "terminal" else bool(danger) or guard.names_outside(text.replace("/", "\\"), opts.get("project")))
        if risky:
            if opts.get("unattended"):
                return "Refused (unattended run): " + (why or "this deletes, pushes, resets or forces, or names a path outside the project.")
            if not ask_approval(emit, "command", f"[{name}] {folder}> {text}"):
                return "The user declined this."
    s = _session(key, name, folder, env)
    if s.busy and text.strip():
        return "Your previous " + name + " call is still running. Call again with an empty " + ("command" if name == "terminal" else "code") + " to read its output, or python_env restart."
    out, done, status = s.run(text, min(int(a.get("timeout_s") or 300), int(opts.get("cmd_cap_s") or 10**6)))
    out = out[-8000:]
    if not done:
        return out + f"\n[still running after {int(a.get('timeout_s') or 300)} s; call {name} again with an empty {'command' if name == 'terminal' else 'code'} to read more]"
    if name == "terminal":
        code, _, cwd = status.partition(" ")
        return out + f"\n[exit code {code}; folder {cwd}]"
    return out + ("\n[error]" if status == "error" else "")


BLOCKED_HOSTS = ("sci-hub", "libgen", "library.lol", "z-lib", "zlibrary", "annas-archive", "booksc", "pdfdrive")
MAX_DOWNLOAD = 20 * 2**30


def fetch_data(a, folder, env):
    """Public data into the project (the user asked the agents to be able to get data themselves)."""
    import urllib.parse
    import urllib.request
    import zipfile
    src = (a.get("source") or "").strip()
    if any(b in src.lower() for b in BLOCKED_HOSTS):
        return "Refused: shadow libraries are never used."
    name = re.sub(r"[^\w.-]+", "_", src.split(":", 1)[-1].rstrip("/").split("/")[-1])[:60] or "download"
    dest = Path(folder) / (a.get("dest") or f"data/{name}")
    if not guard._under(dest.resolve(), Path(folder).resolve()):
        return "Refused: dest must be inside the project."
    dest.mkdir(parents=True, exist_ok=True)
    py = str(plat.venv_python(env)) if env else base_python()

    def run(argv, timeout=6 * 3600):
        r = subprocess.run(argv, cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           env=env_vars(env), creationflags=CREATE_NO_WINDOW)
        return r.returncode, (r.stdout + r.stderr)[-2500:]

    def listing():
        files = [p for p in dest.rglob("*") if p.is_file()]
        return f"\nSaved in {dest}: {len(files)} files, {sum(p.stat().st_size for p in files) / 2**20:.1f} MB\n" + "\n".join(
            f"  {p.relative_to(dest)} ({p.stat().st_size / 2**20:.1f} MB)" for p in files[:25])
    if src.startswith(("hf:", "hf-model:")):
        kind = "model" if src.startswith("hf-model:") else "dataset"
        repo = src.split(":", 1)[1]
        pats = json.dumps(a.get("files") or None)
        code, out = run([py, "-c", f"import os; os.environ['HF_HUB_DISABLE_XET']='1'; from huggingface_hub import snapshot_download as s; "
                                   f"print(s({repo!r}, repo_type={kind!r}, local_dir={str(dest)!r}, allow_patterns={pats}))"])
        if "No module named" in out:
            return f"huggingface_hub is not installed in {env}. Install it into an environment you made (python_env create), then retry.\n{out[-400:]}"
        return ("ok" if code == 0 else f"failed (exit {code})") + f"\n{out[-1200:]}" + (listing() if code == 0 else "")
    if src.startswith(("kaggle:", "kaggle-comp:")):
        kag = shutil.which("kaggle", path=str(plat.venv_bin(env)) + os.pathsep + os.environ.get("PATH", "")) if env else shutil.which("kaggle")
        if not kag:
            return "The kaggle command is not installed in this environment (pip install kaggle into an environment you made). The user's Kaggle login is in ~/.kaggle."
        what = src.split(":", 1)[1]
        argv = [kag, "competitions", "download", "-c", what, "-p", str(dest)] if src.startswith("kaggle-comp:") else [kag, "datasets", "download", "-d", what, "-p", str(dest), "--unzip"]
        code, out = run(argv)
        for z in dest.glob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
        return ("ok" if code == 0 else f"failed (exit {code})") + f"\n{out[-1200:]}" + (listing() if code == 0 else "")
    if not src.startswith(("http://", "https://")):
        return "source must be a URL, hf:owner/name, hf-model:owner/name, kaggle:owner/dataset or kaggle-comp:name"
    fn = Path(urllib.parse.urlparse(src).path).name or "download.bin"
    out_p = dest / fn
    req = urllib.request.Request(src, headers={"User-Agent": "LocalResearchBridge/1.0"})
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(out_p, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            n += len(b)
            if n > MAX_DOWNLOAD:
                f.close()
                out_p.unlink()
                return f"Stopped: larger than {MAX_DOWNLOAD / 2**30:.0f} GB."
            f.write(b)
    if zipfile.is_zipfile(out_p):
        with zipfile.ZipFile(out_p) as zf:
            zf.extractall(dest)
    return "ok" + listing()
