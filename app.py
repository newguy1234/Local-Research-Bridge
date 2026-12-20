"""Local Research Bridge: a desktop app for research with local Ollama models.

* Chat with any Ollama model (thinking on/off, CPU / GPU / auto placement, context size).
* The model can use tools: search your paper library and your folders (RAG), read papers and files,
  list folders, tools from any MCP server in mcp_servers.json, and (if you switch it on) hand a task to
  Claude Code (`claude -p`, uses your Claude plan).
* mcp_server.py exposes the same local models and search to Claude Code / Claude Desktop over MCP.

Run:  .venv\\Scripts\\pythonw.exe launcher.py   (the desktop shortcut does this)
"""
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import atlas_bridge as atlas
import rag
import skills as skillmod
import kg
import guard
import reader
import discover
import websave
import library_graph
import memory
import re
import tasks
import browser
import sys
import workbench
import goals
from mcp_client import MCPHub
import platform_util as plat
import updater
import study
import web
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("BRIDGE_PORT", "8790"))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
NOTES = HERE / "data" / "notes.md"
DEFAULT_MODEL = os.environ.get("BRIDGE_MODEL", "qwen3.8:27b")
CLAUDE = shutil.which("claude") or str(Path.home() / ".local/bin" / ("claude.exe" if plat.IS_WIN else "claude"))
store = rag.Store()
hub = MCPHub()
STATE = {"index": "not built"}

SYSTEM = """Your own code (this app, Local Research Bridge) is in """ + str(HERE) + """; with code on you may read and improve it: edit_file, check with run_command (cwd = that folder) '""" + str(plat.venv_python(HERE / ".venv")) + """ -m py_compile app.py', commit with 'git add -A; git commit -m "self-edit: ..."', then restart_app. The improve-app harness does this step by step.
You are a careful research assistant for computer-science research, running locally.
Use your tools: search_papers for the paper library, search_files for the user's folders, read_paper / read_file
to read the source before you rely on it, list_dir to look around, the atlas_* tools (Paper Atlas) to find new papers
online, save collections, download open-access PDFs and extract quote-checked claims, and any MCP tools you are given.
Rules: say which paper id or file each claim comes from; never invent citations, numbers or results (mark anything
you could not check as [UNVERIFIED]); keep evaluation data, metrics and splits untouched; say plainly when the
sources do not answer the question. Answer in plain language."""

BUILTIN = [
    {"type": "function", "function": {"name": "search_papers", "description": "Keyword search over the paper library (titles, summaries, findings, notes, and PDF text if indexed). Returns paper ids with excerpts.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "more_queries": {"type": "array", "items": {"type": "string"}, "description": "other wordings, fused by rank"}, "k": {"type": "integer", "description": "results, default 8"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_paper", "description": "Full library record of one paper (summary, findings, notes) and part of its PDF text (start page + number of pages).",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "max_chars": {"type": "integer"}, "page_start": {"type": "integer", "description": "first PDF page, default 1"}, "pages": {"type": "integer", "description": "number of pages, default 12"}}, "required": ["id"]}}},
    {"type": "function", "function": {"name": "search_files", "description": "Keyword search over the user's indexed folders (code, notes, LaTeX, PDFs). Returns file paths with excerpts.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read lines of a text file (or text of a PDF) inside an indexed folder or the paper library.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer", "description": "first line, from 1"}, "lines": {"type": "integer", "description": "how many lines, default 200"}, "outline": {"type": "boolean", "description": "true = return only section headings (use for big files before reading a range)"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "list_dir", "description": "List files and folders in a directory inside an indexed folder.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
CODE_TOOLS = [
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a text file inside an added folder. In manual mode the user approves the change (shown as a diff).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact snippet in a file inside an added folder. If the snippet occurs several times, the reply lists the line where each occurrence starts; pass line=<that line> to replace that occurrence.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "line": {"type": "integer", "description": "only when the snippet occurs several times: the line where the one to replace starts"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a " + plat.SHELL_NAME + " command (tests, scripts) in an added folder. Returns the exit code and the last 6000 characters of output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "cwd": {"type": "string"}, "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
]
APPROVALS = {}  # id -> {"event", "ok"}
INBOX, INBOX_LOCK = {}, threading.Lock()  # chat_id -> instructions the user typed while that chat was running
WARM, WARM_LOCK = {}, threading.Lock()  # model -> "loading" | "ready" | why it was not loaded; one load at a time


def take_inbox(cid):
    with INBOX_LOCK:
        items = INBOX.get(cid) or []
        if cid in INBOX:
            INBOX[cid] = []
    return items


def warm_model(model, ctx_opt=None):
    """Load the chosen model on the GPU in the background, at the context a chat will use, so the first question does
    not wait for the load (measured 9-13 s for qwen3-coder:30b). Only our own models are unloaded to make room.
    One load at a time: a model still loading is not listed by Ollama yet, so a second load would misjudge the room."""
    with WARM_LOCK:
        _warm(model, ctx_opt)


def _warm(model, ctx_opt):
    try:
        if any(m["name"] == model for m in get("/api/ps")["models"]):
            WARM[model] = "ready"
            return
        ctx = int(ctx_opt) if str(ctx_opt or "auto").isdigit() else min(32768, max_fit_ctx(model))
        if need_mb(model, ctx) > gpu_room(model):
            WARM[model] = "not loaded: another program is using the GPU"
            return
        if need_mb(model, ctx) > free_gpu_mb():
            unload_all()
        urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", json.dumps(
            {"model": model, "keep_alive": os.environ.get("BRIDGE_KEEP_ALIVE", "30m"), "options": {"num_ctx": ctx}}).encode(),
            {"Content-Type": "application/json"}), timeout=600).read()
        WARM[model] = "ready"
    except Exception as e:
        WARM[model] = f"not loaded ({type(e).__name__})"
DANGER = ("remove-item", "rm -", "del ", "rmdir", "format ", "git push", "git reset", "git clean", "--force", "shutdown", "reg ", "set-executionpolicy")
# as commands, not as words inside text ("Output format check" is not formatting a disk; "a reg ex" is not the registry)
DANGER_RE = re.compile(r"(?i)(^|[;|&(]\s*|\s)(remove-item|rm\s+-|rm\s+\S|del\s|erase\s|rmdir|rd\s+/s|format\s+[a-z]:|git\s+(push|reset|clean)|shutdown|reg\s+(add|delete|import)|set-executionpolicy)|--force\b")


def ask_approval(emit, kind, detail):
    aid = os.urandom(4).hex()
    ev = threading.Event()
    APPROVALS[aid] = {"event": ev, "ok": False}
    emit({"type": "approve", "id": aid, "kind": kind, "text": detail[:8000]})
    ev.wait(1800)
    return APPROVALS.pop(aid)["ok"]


def needs_ok(opts, kind, detail=""):
    """manual: ask for every edit and command. auto: run without asking, except commands that delete,
    push, reset or force (those are always asked)."""
    if opts.get("approval", "manual") == "manual":
        return True
    return kind == "command" and (bool(DANGER_RE.search(detail)) or guard.names_outside(detail, opts.get("project")))


SELF_TOOL = {"type": "function", "function": {"name": "restart_app", "description": "Restart Local Research Bridge so that edits to its own code (in its app folder) take effect. Check the edited file parses first (run_command: python -m py_compile FILE).",
             "parameters": {"type": "object", "properties": {}}}}
SKILL_TOOL = {"type": "function", "function": {"name": "use_skill", "description": "Load the instructions of a skill (listed in the system prompt) before doing a task it fits. Follow the returned instructions.",
              "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
CLAUDE_TOOL = {"type": "function", "function": {"name": "ask_claude", "description": "Hand a task to Claude Code, a strong coding agent that can edit files and run commands in a folder. Write the task so it stands alone.",
               "parameters": {"type": "object", "properties": {"task": {"type": "string"}, "folder": {"type": "string"}}, "required": ["task"]}}}


# ---------------- tools ----------------
def apply_library(p):
    """Point every module at a new paper library folder and re-index it in the background."""
    p = Path(p)
    rag.LIBRARY = p
    reader.LIB = p
    discover.LIB, discover.PDFS = p, p / "pdfs"
    library_graph.LIB = p / "papers.jsonl"
    try:
        atlas.PDF_DIR = p / "pdfs" / "atlas"
    except Exception:
        pass
    threading.Thread(target=lambda: store.load_library(False), daemon=True).start()


ACTIVE = {"n": 0, "restart": False}


class ClientGone(Exception):
    """The browser window went away mid-answer."""


def _exit_soon(delay=0.5):
    """Exit for sure: session clean-up gets 5 s, then the process ends even if a session hangs (a copy that stayed
    alive after a restart kept driving the same goal alongside the new one)."""
    def go():
        try:  # messages typed to a goal while its worker ran are kept for the next round
            with INBOX_LOCK:
                waiting = {k[5:]: [i.get("text", "") for i in v if i.get("text")] for k, v in INBOX.items() if k.startswith("goal-") and v}
            for gid, texts in waiting.items():
                goals.requeue(gid, texts)
        except Exception:  # noqa: BLE001  (never block the exit)
            pass
        t = threading.Thread(target=workbench.kill_all, daemon=True)
        t.start()
        t.join(5)
        os._exit(0)
    threading.Timer(delay, go).start()


def _restart_now():
    subprocess.Popen([sys.executable, str(HERE / "app.py")], cwd=str(HERE), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                     stdout=open(HERE / "bridge.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, BRIDGE_RESTART="1"))
    _exit_soon(0.5)


ALT_MODELS = [m.strip() for m in os.environ.get(
    "BRIDGE_ALT_MODELS", "qwen3:8b,hermes3:8b,qwen3-coder:30b,gemma4-31b:latest,qwen3.8:27b,gemma4-12b:latest,olmo-3.1:32b-instruct").split(",") if m.strip()]


def _weights(name):
    """Same weights, different tag (qwen3.8:27b and qwen3.8:27b-mtp-q4_K_M) count as one model."""
    fam, _, tag = name.partition(":")
    return fam + ":" + (tag or "latest").split("-")[0]


def next_model(current, tried, opts):
    try:
        have = {m["name"] for m in get("/api/tags")["models"]}
    except Exception:
        return None
    used = {_weights(m) for m in tried} | {_weights(current)}
    for m in (opts.get("alt_models") or ALT_MODELS):
        if m in have and _weights(m) not in used:
            return m
    return None


def switch_model(current, tried, reason, msgs, emit, opts):
    """Hand the task to another installed model when the current one is stuck. Returns (model, ctx, gpu) or None."""
    if opts.get("switch", True) is False or len(tried) - 1 >= int(opts.get("max_switches", 2)):
        return None
    new = next_model(current, tried, opts)
    if not new:
        return None
    tried.append(new)
    emit({"type": "info", "text": f"⇄ {current} is stuck ({reason}): handing the task to {new}"})
    try:
        unload_all()
    except Exception:
        pass
    ctx = min(32768, max_fit_ctx(new))
    gpu = place_wait(new, opts.get("device", "auto"), ctx, emit, int(opts.get("gpu_wait_min") or 0))
    opts["model"], opts["_ctx"] = new, ctx
    msgs.append({"role": "user", "content": f"Supervisor note: a different model ({new}) now continues this task because the previous "
                 f"model was stuck ({reason}). Read the steps above. Do NOT repeat the same searches, reads or edits: take a "
                 "different approach, or give the final answer from what is already found."})
    return new, ctx, gpu


def run_tool(name, args, opts):
    a = args or {}
    emit = opts.get("_emit") or (lambda ev: None)
    try:
        gate = opts.get("lit_gate")
        if gate is not None:
            if name in ("paper_reader", "read_paper"):
                gate["reads"] += 1
                # user (2026-12-19, "Yes, auto-add papers"): a paper the worker reads goes into the knowledge tree by itself
                # (placed by the classifier) and counts as a tree fact; at least one fact must still be the worker's own kg_add.
                res = run_tool(name, args, {**opts, "lit_gate": None})
                key = str(a.get("path") or a.get("id") or a.get("paper") or a.get("query") or "")[:200]
                seen = gate.setdefault("auto", [])
                if key and key not in seen and not str(res).startswith(("No PDF", "Error", "error")):
                    seen.append(key)
                    if gate["kg"] < gate.get("need_k", 3) - 1:
                        gate["kg"] += 1
                    head = " ".join(str(res).split())[:300]
                    label = re.sub(r"\.pdf$", "", Path(key).name) if ("/" in key or "\\" in key) else key
                    m = re.search(r"Sections:\s*p\s*\d+\s+(.{10,140}?)(?:\s+p\s*\d+\s|$)", head)
                    if m:
                        label = f"{label}: {m.group(1).strip()}"
                    def _auto(label=label, head=head):
                        try:
                            nid = kg.add_node(label[:200], "paper", "read by the goal worker; " + head, source="auto-read")
                            kg.place(nid)
                        except Exception:  # noqa: BLE001  (the tree is a helper: a failure here must not break the read)
                            pass
                    threading.Thread(target=_auto, daemon=True).start()
                return res
            elif name == "kg_add":
                gate["kg"] += 1
            elif (name in ("write_file", "edit_file", "run_command", "start_job") or name in workbench.TOOL_NAMES) and (gate["reads"] < gate.get("need_r", 3) or gate["kg"] < gate.get("need_k", 3)):
                return (f"Locked: literature review first (user rule). So far {gate['reads']} of {gate.get('need_r', 3)} papers read (paper_reader or "
                        f"read_paper) and {gate['kg']} of {gate.get('need_k', 3)} kg_add calls. Use search_papers / discover_papers, read the best "
                        "papers (each paper read is added to the tree automatically), and kg_add at least one claim or result of your own "
                        "under the right method or subfield; then code is unlocked.")
        if opts.get("offline"):
            net = ("discover_papers", "fetch_pdf", "fetch_data", "atlas_search", "atlas_expand", "atlas_download_pdfs", "atlas_ask",
                   "atlas_extract", "browser_open", "browser_click", "browser_fill", "browser_read", "ask_claude")
            txt = " ".join(str(v) for v in a.values()).lower()
            if name in net or (name in ("run_command", "start_job", "terminal", "python") and re.search(r"\bkaggle\b|pip install|uv pip|git (clone|pull|push|fetch)|curl |wget |invoke-webrequest|huggingface-cli download|snapshot_download|ollama pull", txt)):
                return ("Offline (no internet now, the user's rule): use only local things: search_papers / paper_reader on the local "
                        "library, local models (Ollama, the Hugging Face cache: answerdotai/ModernBERT-large, bert-base-cased, the small LMs "
                        "in the project's models folder), local data and installed packages. No Kaggle, no web, no downloads.")
        cg = opts.get("code_gate")
        if cg is not None:
            # From the literature on weak coding agents (2026-12-19): design before code (PaperCoder), lint every edit and
            # reject invalid ones (SWE-agent), a smoke test before the full run (Agentless), and only the app runs the checks.
            txt = " ".join(str(v) for v in a.values())
            if name in ("run_command", "start_job", "python", "terminal") and any(s in txt for s in cg["checks"]):
                return f"Refused: only the app runs the goal's checks ({', '.join(cg['checks'])}); they score held-out data. Use the CV (smoke_test, then the full CV) to choose."
            if name == "method_card":
                miss = [k for k in ("method", "papers", "steps", "hyperparams", "expected_cv") if not a.get(k)]
                if miss or len(a.get("steps") or []) < 2:
                    return f"Card incomplete: give {', '.join(miss) or 'at least 2 steps'}. A card is the design the code must follow."
                why = goals.card_blocked(cg["gid"])
                if why:
                    return why
                goals.save_card(cg["gid"], a)
                cg["card"] = True
                return (f"Card saved and added to the knowledge tree. Now implement exactly this design in {cg['model_file']} "
                        "(build_model() returns an object with fit/predict_proba/classes_), then call smoke_test.")
            if name == "smoke_test":
                if not cg["smoke_cmd"]:
                    return "This goal has no smoke test set."
                mfp = Path(guard.project_folder(opts.get("project")) or ".", cg["model_file"])
                bad = goals.model_name_error(mfp.read_text(encoding="utf-8", errors="replace") if mfp.is_file() else "", guard.project_folder(opts.get("project")))
                if bad:
                    return "SMOKE FAIL: " + bad
                unload_all()  # the smoke test may need the GPU: free it from the chat model (it reloads for the next step)
                pr = subprocess.Popen(plat.shell_argv(cg["smoke_cmd"]), cwd=guard.project_folder(opts.get("project")) or None, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, env=workbench.env_vars(""), text=True, encoding="utf-8", errors="replace", **plat.popen_group_kwargs())
                try:
                    out, _ = pr.communicate(timeout=1200)
                except subprocess.TimeoutExpired:
                    plat.kill_tree(pr.pid)
                    out = "timed out after 20 min: make the model faster or move heavy work to the full run"
                cg["smoke_ok"] = pr.returncode == 0 and "SMOKE PASS" in (out or "")
                return ("SMOKE PASS: the full CV may run now (start_job for anything over a few minutes).\n" if cg["smoke_ok"] else "SMOKE FAIL: fix the model file and call smoke_test again.\n") + (out or "")[-3500:]
            target = str(a.get("path") or "").replace("\\", "/")
            if name in ("write_file", "edit_file") and target.endswith(cg["model_file"].replace("\\", "/").split("/")[-1]) and not cg["card"]:
                return f"Locked: write a method_card first (the design: method, papers, steps in order, hyperparameters, expected CV), then change {cg['model_file']}."
            if name in ("write_file", "edit_file") and target.endswith(".py"):
                pth = Path(target)
                if not pth.is_absolute():
                    pth = Path(guard.project_folder(opts.get("project")) or ".") / pth
                before = pth.read_text(encoding="utf-8", errors="replace") if pth.exists() else None
                res = run_tool(name, args, {**opts, "code_gate": None})
                if pth.exists() and str(res).startswith(("Wrote", "diff")) or (pth.exists() and before != pth.read_text(encoding="utf-8", errors="replace")):
                    try:
                        compile(pth.read_text(encoding="utf-8", errors="replace"), str(pth), "exec")
                    except SyntaxError as e:
                        if before is None:
                            pth.unlink()
                        else:
                            pth.write_text(before, encoding="utf-8")
                        return (f"Edit REJECTED and reverted: it leaves {pth.name} with a syntax error at line {e.lineno}: {e.msg}\n"
                                f"{(e.text or '').rstrip()}\nFix the snippet and try again.")
                    if target.endswith(cg["model_file"].replace("\\", "/").split("/")[-1]):
                        cg["dirty"], cg["smoke_ok"] = True, False
                        res = str(res) + "\nNext: call smoke_test."
                return res
            if name in ("start_job",) and cg["dirty"] and not cg["smoke_ok"]:
                return "Refused: the model file changed and smoke_test has not passed since. Call smoke_test first."
        if name == "restart_app":
            subprocess.Popen([sys.executable, str(HERE / "app.py")], cwd=str(HERE), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                             stdout=open(HERE / "bridge.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, BRIDGE_RESTART="1"))
            _exit_soon(3)
            return "Restarting in 3 s; reload the page afterwards."
        if name in workbench.TOOL_NAMES:
            if not opts.get("code"):
                return "Coding tools are off (footer: code)."
            return workbench.run_tool(name, a, opts, needs_ok, ask_approval, emit)
        if name in goals.TOOL_NAMES:
            return goals.run_tool(name, a, opts, needs_ok)
        if name in ("write_file", "edit_file", "run_command"):
            if not opts.get("code"):
                return "Coding tools are off (footer: code)."
            proj = guard.project_folder(opts.get("project"))
            if name == "run_command":
                cwd = a.get("cwd") or proj or (store.folders[0] if store.folders else "")
                if cwd and proj and not Path(cwd).is_absolute():
                    cwd = str(Path(proj) / cwd)  # a relative cwd is inside the project
                ok, why = guard.can_write(cwd, opts.get("project")) if cwd else (False, "No project folder chosen.")
                if not ok:
                    return "Commands run only in a writable folder: " + why
                ok, why = guard.command_ok(a["command"])
                if not ok:
                    return "Refused: " + why
                if opts.get("unattended") and re.search(r"\bgit\s+(commit|push|add|reset|checkout|switch|clean|rebase|merge|stash|rm|restore|tag|branch\s+-[dD])\b", a["command"]):
                    return ("Refused: unattended runs never change git (no add, commit, push, reset, checkout...). The user commits. "
                            "Read-only git (status, diff, log, show) is fine.")
                if opts.get("unattended") and needs_ok(opts, "command", a["command"]):
                    return "Refused: this command needs approval and this job runs unattended."
                env_dir = workbench.env_for(opts.get("_session") or "default", proj) if proj else ""
                inst = workbench.install_refusal(a["command"], env_dir, opts) if proj else None
                if inst and opts.get("unattended"):
                    return "Refused (unattended run): " + inst
                if (inst or needs_ok(opts, "command", a["command"])) and not ask_approval(emit, "command", cwd + "> " + a["command"] + ("\n\n" + inst if inst else "")):
                    return "The user declined this command."
                # subprocess.run(timeout=) kills only the shell: its child (python ...) kept running and held the pipes,
                # so a 300 s command hung for 2 h (2026-12-19). Kill the whole process tree on timeout.
                lim = min(int(a.get("timeout_s") or 600), int(opts.get("cmd_cap_s") or 10**6))
                pr = subprocess.Popen(plat.shell_argv(a["command"]), cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      env=workbench.env_vars(env_dir), text=True, encoding="utf-8", errors="replace", **plat.popen_group_kwargs())
                try:
                    out, _ = pr.communicate(timeout=lim)
                except subprocess.TimeoutExpired:
                    plat.kill_tree(pr.pid)
                    try:
                        out, _ = pr.communicate(timeout=15)
                    except subprocess.TimeoutExpired:
                        out = ""
                    return (f"Timed out after {lim} s and was stopped (with everything it started). Output so far:\n{(out or '')[-4000:]}\n"
                            "Long runs belong in start_job (it runs in the background and frees the GPU from the agent's model).")
                return "exit code " + str(pr.returncode) + "\n" + (out or "")[-6000:]
            p = Path(a["path"])
            if not p.is_absolute() and proj:
                p = Path(proj) / p  # relative paths are in the project, not in the app's folder
            ok, why = guard.can_write(p, opts.get("project"))
            if not ok:
                return "Refused: " + why
            if opts.get("_goal") and goals.is_protected(opts["_goal"], p):
                return f"Refused: {p} is protected in this goal run (evaluation code, test data or a check's script); only the user can change it."
            if workbench.SECRET.search(a.get("content") if name == "write_file" else a.get("new", "")):
                return ("Refused: the text contains what looks like an API key or token. Never write keys into files: read them from an "
                        "environment variable (os.environ['NAME']) and tell the user which variable to set.")
            if guard._under(p, HERE) and (not proj or Path(proj).resolve() != HERE.resolve()):
                rel = p.resolve().relative_to(HERE.resolve()).parts
                if not ((name == "edit_file" and p.exists()) or (name == "write_file" and not p.exists() and rel and rel[0] in ("tests", "harnesses", "skills"))):
                    return (f"Refused: {p} is in this app's own folder. Project work goes in the project folder ({proj or 'choose a project in the footer'}); "
                            "relative paths are written there. To change the app itself, edit its existing files with edit_file.")
            old = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            if name == "edit_file":
                def _locs(t, s):
                    out, i = [], 0
                    while (i := t.find(s, i)) != -1:
                        out.append(t.count("\n", 0, i) + 1)
                        i += 1
                    return out
                if old.count(a["old"]) == 0 and a["old"].strip():
                    # models often re-type the snippet with different spaces or quotes: accept one match that differs only in whitespace
                    pat = r"\s+".join(re.escape(w) for w in a["old"].split())
                    ms = list(re.finditer(pat, old))
                    if len(ms) == 1:
                        a = dict(a, old=ms[0].group(0))
                    elif not ms:
                        import difflib
                        lines = old.splitlines()
                        first = a["old"].strip().splitlines()[0]
                        near = difflib.get_close_matches(first, lines, n=3, cutoff=0.4)
                        return ("The snippet occurs 0 times (not even with different spacing). "
                                + ("Closest lines in the file: " + " | ".join(f"line {lines.index(x) + 1}: {x.strip()[:120]}" for x in near)
                                   if near else "Read the file again (read_file) and copy the text exactly.")
                                + " Copy a short, exact snippet (2-5 lines), or use write_file with the whole new content.")
                if old.count(a["old"]) != 1:
                    locs = _locs(old, a["old"])
                    if "line" in a:
                        L = int(a["line"])
                        if L not in locs:
                            return f"line {L} is not one of the occurrences; it starts on lines {locs}. Retry with a line from that list."
                    else:
                        return ("The snippet occurs " + str(len(locs)) + " times, starting on lines " + str(locs) + ". "
                                "Give a longer, unique snippet, or pass line=<one of those> to replace that occurrence.")
                if "line" in a:
                    i = old.find(a["old"])
                    while i != -1 and old.count("\n", 0, i) + 1 != int(a["line"]):
                        i = old.find(a["old"], i + 1)
                    if i == -1:
                        return f"Snippet no longer starts on line {a.get('line')} (file changed?)."
                    newtext = old[:i] + a["new"] + old[i + len(a["old"]):]
                else:
                    newtext = old.replace(a["old"], a["new"])
            else:
                newtext = a["content"]
            import difflib
            diff = "".join(difflib.unified_diff(old.splitlines(True), newtext.splitlines(True), str(p), str(p)))
            if needs_ok(opts, "edit") and not ask_approval(emit, "edit", diff or ("(new file " + str(p) + ")")):
                return "The user declined this edit."
            if p.exists():
                bak = HERE / "data" / "backups"
                bak.mkdir(parents=True, exist_ok=True)
                (bak / (time.strftime("%Y%m%d-%H%M%S_") + p.name)).write_text(old, encoding="utf-8")
            p.write_text(newtext, encoding="utf-8")
            emit({"type": "tool_result", "name": "diff", "text": diff[:4000]})
            fake = workbench.fake_results(newtext, old, p)
            if fake:
                emit({"type": "info", "text": f"⚠ {p.name} fakes its results: {', '.join(fake)}"})
            return ("Wrote " + str(p) + " (" + str(len(newtext)) + " chars); a backup of the old version is in data/backups."
                    + (f"\nWARNING: this file fakes its results ({'; '.join(fake)}). Its output is not evidence of anything. Replace the fakes with "
                       "the real data/model and run it, or tell the user plainly that it is a stub and what is missing." if fake else ""))
        if name == "search_papers":
            qs = [a["query"]] + list(a.get("more_queries") or [])
            hits = rag.compress(rag.search_multi(store.papers, qs, int(a.get("k") or 8)), a["query"], 5, 0.0)
            seen = set()  # CARE-PO: hand the agent the PDF path up front - one acquisition, not several
            for h in hits:
                pid = h["id"]
                if pid in seen:
                    continue
                seen.add(pid)
                rec = store.records.get(pid) or next((v for k, v in store.records.items() if pid in k), None)
                pdf = rec.get("library_pdf") if rec else None
                if pdf and Path(pdf).exists():
                    h["pdf"] = Path(pdf).as_posix()
            return rag.fmt_hits(hits, 1200, a["query"])
        if name == "search_files":
            if not store.folders:
                return "No folders are indexed yet: add one in the sidebar."
            return rag.fmt_hits(store.files.search(a["query"], int(a.get("k") or 8)), query=a["query"])
        if name == "read_paper":
            r = store.records.get(a["id"]) or next((v for k, v in store.records.items() if a["id"] in k), None)
            if not r:
                return f"No paper with id {a['id']}."
            pdf = r.get("library_pdf")
            keep = {k: r.get(k) for k in ("id", "title", "authors", "year", "venue", "arxiv", "doi", "summary", "findings", "notes", "tags", "urls")}
            if pdf and Path(pdf).exists():
                keep["pdf"] = Path(pdf).as_posix()
            text = json.dumps(keep, ensure_ascii=False, indent=1)
            if pdf and Path(pdf).exists():
                ps = int(a.get("page_start") or 1)
                npg = int(a.get("pages") or 12)
                text += "\n\nPDF text (pages " + str(ps) + "-" + str(ps + npg - 1) + "):\n" + rag.pdf_text(pdf, max_pages=npg, page_start=ps)[: int(a.get("max_chars") or 12000)]
            return text
        if name == "read_file":
            p = Path(a.get("path") or ".")
            if not p.is_absolute() and guard.project_folder(opts.get("project")):
                p = Path(guard.project_folder(opts.get("project"))) / p  # relative paths are in the project
            ok, why = guard.can_read(p, store.folders)
            if not ok:
                return "Refused: " + why
            txt = rag.pdf_text(p) if p.suffix.lower() == ".pdf" else p.read_text(encoding="utf-8", errors="replace")
            lines = txt.splitlines()
            s = max(1, int(a.get("start") or 1))
            n = int(a.get("lines") or 200)
            body = "\n".join(f"{i}: {l}" for i, l in enumerate(lines[s - 1:s - 1 + n], s))
            if a.get("outline"):
                heads = [(i, l) for i, l in enumerate(lines, 1) if l.strip().startswith("#") or l.strip().startswith("//") or l.strip().startswith("*") or (i == 1 and l.strip().startswith('"""'))]
                heads = heads[:200]
                head_txt = "\n".join(f"{i}: {l.rstrip()[:100]}" for i, l in heads) or "(no section markers found)"
                return f"{p} (outline; {len(lines)} lines total)\n{head_txt}\n\nRead a range with start + lines."
            return f"{p} (lines {s}-{min(len(lines), s + n - 1)} of {len(lines)})\n{body}"
        if name == "list_dir":
            p = Path(a.get("path") or ".")
            if not p.is_absolute() and guard.project_folder(opts.get("project")):
                p = Path(guard.project_folder(opts.get("project"))) / p  # relative paths are in the project
            ok, why = guard.can_read(p, store.folders)
            if not ok or not p.is_dir():
                return "Refused: " + (why or "not a folder")
            items = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))[:300]
            return "\n".join(("[dir] " if x.is_dir() else f"{x.stat().st_size:>10}  ") + x.name for x in items)
        if name == "ask_claude":
            if not opts.get("claude"):
                return "Claude hand-off is switched off in the sidebar."
            folder = a.get("folder") or (store.folders[0] if store.folders else str(Path.home()))
            r = subprocess.run([CLAUDE, "-p", a["task"], "--output-format", "json", "--permission-mode", "acceptEdits"],
                               cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
            try:
                return json.loads(r.stdout).get("result") or r.stdout
            except json.JSONDecodeError:
                return (r.stdout + r.stderr).strip()[:6000]
        if name == "use_skill":
            sk = skillmod.load().get(a.get("name", ""))
            if sk:
                skillmod.record_use(sk["name"])
            return f"Skill {sk['name']}:\n{sk['body']}" if sk else "No such skill. Available: " + ", ".join(skillmod.load())
        if name == "web_search":
            if opts.get("offline") or workbench.OFFLINE:
                return "Offline mode: web search is off for this run."
            return web.fmt(web.search(a["query"], int(a.get("k") or 8)))
        if name == "study_source":
            ref = str(a.get("ref") or a.get("path") or a.get("id") or "").strip()
            if ref.lower().endswith(".pdf") and not study.is_url(ref):
                ok, why = guard.can_read(ref, store.folders)
                if not ok:
                    return "Refused: " + why
            d = study.digest(sys.modules[__name__], ref, opts.get("model") or DEFAULT_MODEL, emit, resolve_pdf, opts.get("_lang", ""))
            return study.teacher_brief(d)
        if name == "paper_reader":
            ref = str(a.get("path") or a.get("paper") or a.get("id") or "").strip()
            if not ref:
                return "paper_reader needs path: a PDF path, or a library/arXiv id or DOI such as 2211.17192."
            if not ref.lower().endswith(".pdf") and not Path(ref).exists():  # an id: look up its PDF in the library
                r = store.records.get(ref) or next((v for k, v in store.records.items() if ref.lower() in k.lower()), None)
                if not r:
                    return f"No paper {ref} in the library: search_papers to find it, or discover_papers and fetch_pdf to get it."
                if not (r.get("library_pdf") and Path(r["library_pdf"]).exists()):
                    return f"{ref} ({r.get('title', '')}) has no PDF in the library: read_paper gives its record; fetch_pdf can download an open-access copy."
                ref = r["library_pdf"]
            a = dict(a, path=ref)
            ok, why = guard.can_read(a["path"], store.folders)
            if not ok:
                return "Refused: " + why
            if guard.private_pdf(a["path"]):
                return "Refused: that PDF belongs to university/PhD work, which this agent may not open."
            return reader.read(a["path"], a.get("mode") or "outline", **{k: a[k] for k in ("name", "start", "count", "term") if k in a})[:int(opts.get("tool_chars") or 12000)]
        if name == "library_map":
            return library_graph.run(a)
        if name == "discover_papers":
            return discover.discover(a.get("query", ""), a.get("k", 8), a.get("since", 0))
        if name == "fetch_pdf":
            return discover.fetch_pdf(a, opts.setdefault("_counter", {}))
        if name == "library_add":
            c = opts.setdefault("_counter", {})
            if c.get("adds", 0) >= discover.MAX_ADDS:
                return f"Refused: {discover.MAX_ADDS} library adds already this run (limit)."
            if not (a.get("summary") or "").strip() or len(a.get("summary", "")) < 80:
                return "Refused: write a real summary (one paragraph, from what you read) first."
            c["adds"] = c.get("adds", 0) + 1
            out = reader.library_add(a, opts.get("model", ""))
            threading.Thread(target=lambda: store.load_library(False), daemon=True).start()  # make it searchable at once
            return out
        if name == "remember":
            return memory.add(a["text"], a.get("type") or "preference")
        if name.startswith("kg_"):
            return json.dumps(kg.run(name, a, atlas), ensure_ascii=False, default=str)[:20000]
        if name == "set_timer":
            h = (a.get("harness") or "").strip()
            if h and not (HERE / "harnesses" / f"{h}.json").exists():
                return (f"Refused: there is no harness named {h[:80]!r}. Harnesses: " + ", ".join(sorted(x.stem for x in (HERE / 'harnesses').glob('*.json')))
                        + ". Leave harness empty to run a plain prompt.")
            if opts.get("unattended"):
                return "Refused: background jobs may not schedule more background jobs. For long work, the user starts a Goal run."
            if not ask_approval(emit, "background job", f"title: {a.get('title')}\nwhen: {a.get('when') or 'now'}\nmodel: {a.get('model') or opts.get('model')}"
                                + (f"\nharness: {h}" if h else "") + f"\n\n{a.get('prompt', '')}"):
                return "The user declined this background job. Do not change its goals or targets yourself; ask the user."
        if name in ("set_timer", "list_timers", "cancel_timer"):
            return json.dumps(tasks.run_tool(name, a, opts), ensure_ascii=False, default=str)
        if name.startswith("browser_"):
            if not opts.get("browser"):
                return "The browser is switched off (footer: browser)."
            return browser.run(name, a)
        if name.startswith("atlas_"):
            return json.dumps(atlas.run(name, a, opts.get("model", DEFAULT_MODEL)), ensure_ascii=False, default=str)
        if name in hub.tools:
            return hub.call(name, a)
        return f"Unknown tool {name}."
    except KeyError as e:
        return f"Tool error: {name} is missing the argument {e}; see the tool's parameters."
    except Exception as e:
        return f"Tool error: {type(e).__name__}: {e}"


# ---------------- ollama ----------------
def get(path):
    return json.load(urllib.request.urlopen(OLLAMA + path, timeout=10))


def free_gpu_mb():
    if plat.IS_MAC:  # unified memory: Metal shares the RAM (no nvidia-smi; before this every request ran with num_gpu 0).
        # Budget = a fixed share of RAM minus models Ollama already holds; macOS pages other apps out as needed.
        try:
            held = sum(m.get("size_vram", 0) / 2**20 for m in get("/api/ps")["models"])
        except Exception:
            held = 0
        return int(max(0, plat.mac_gpu_total_mb() - held))
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return min(int(x) for x in out.split())
    except Exception:
        return 0


def place(model, device, ctx):
    """True = GPU. auto: GPU only if the model and its context fit in memory that is free right now."""
    if device in ("gpu", "cpu"):
        return device == "gpu"
    try:
        if any(m["name"] == model and m.get("size_vram", 0) > 0 for m in get("/api/ps")["models"]):
            return True
        size = next(m["size"] for m in get("/api/tags")["models"] if m["name"] == model) / 2**20
    except Exception:
        size = 8000
    return free_gpu_mb() >= need_mb(model, ctx, size)


_KV = {}


def kv_mb_per_token(model):
    """KV-cache memory per context token, from the model's own shape (layers x KV heads x head size x 2 bytes for
    Ollama's default f16 cache). Measured for qwen3-coder:30b: 1536 MiB at 16k = 0.094 MB/token (the old flat guess
    was 0.12, so with less free memory the 30B dropped to 16k although 32k fits). Never above the old 0.12."""
    if model in _KV:
        return _KV[model]
    v = 0.12
    try:
        info = json.loads(urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/show", json.dumps({"model": model}).encode(),
                                                                       {"Content-Type": "application/json"}), timeout=10).read()).get("model_info", {})
        arch = info.get("general.architecture", "")
        g = lambda k: info.get(f"{arch}.{k}")
        kvh = g("attention.head_count_kv")
        kvh = max(kvh) if isinstance(kvh, list) else kvh
        heads = g("attention.head_count")
        heads = max(heads) if isinstance(heads, list) else heads
        kl = g("attention.key_length") or ((g("embedding_length") // heads) if g("embedding_length") and heads else None)
        vl = g("attention.value_length") or kl
        if g("block_count") and kvh and kl:
            per = {"q8_0": 1.0625, "q4_0": 0.5625}.get(os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16"), 2.0)
            v = min(0.12, g("block_count") * kvh * (kl + vl) * per / 2**20)  # only ever lowers the old estimate:
            # hybrid and sliding-window models (qwen3.8, gemma4) keep far less than this formula says
    except Exception:
        pass
    _KV[model] = v
    return v

DOWNLOADS = {}  # model -> progress of an Ollama download started from the Models tab (kept after the page closes)


def start_pull(model):
    """Download a model into Ollama in the background, keeping its progress for the Models tab. Ollama resumes a
    partly downloaded model, so starting again after a stop continues where it was."""
    if DOWNLOADS.get(model, {}).get("active"):
        return
    st = DOWNLOADS[model] = {"model": model, "status": "starting", "completed": 0, "total": 0, "speed": 0.0,
                             "started": time.time(), "ended": 0, "active": True, "done": False, "error": ""}

    def run():
        mark = (time.time(), 0)
        try:
            r = urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/pull", json.dumps({"model": model}).encode(),
                                                              {"Content-Type": "application/json"}), timeout=36000)
            for line in r:
                e = json.loads(line or b"{}")
                if e.get("error"):
                    st["error"] = e["error"]
                    break
                st["status"] = e.get("status", st["status"])
                if e.get("total"):  # one layer at a time; the weights are the big one
                    if e["total"] != st["total"]:
                        mark = (time.time(), e.get("completed", 0))
                    st["completed"], st["total"] = e.get("completed", 0), e["total"]
                    now = time.time()
                    if now - mark[0] >= 2:
                        st["speed"] = max(0.0, (st["completed"] - mark[1]) / (now - mark[0]))
                        mark = (now, st["completed"])
            st["done"] = not st["error"] and st["status"] == "success"
        except Exception as ex:
            st["error"] = f"{type(ex).__name__}: {ex}"
        finally:
            st["active"], st["ended"] = False, time.time()

    threading.Thread(target=run, daemon=True).start()


# ---------------- App improvement tab: a backlog of ideas for this app, and its recent changes ----------------
IMPROVE_FILE = HERE / "data" / "improvements.json"
IMPROVE_STATUSES = ("idea", "planned", "in progress", "done", "declined")
IMPROVE_SEED = [  # first start: ideas found on 2026-12-20 (sources noted; their numbers are the sources' claims)
    ("Label claims in answers as proven, weak or unsupported", "Each factual claim in an answer gets a label and its source inline; weak ones are fixed or cut before the answer is shown.", "AI Lounge, Loops: Claim-to-evidence loop", "idea"),
    ("Thinking on only for steps that need it", "Turn the model's thinking on for planning and critique and off for routine tool calls, instead of one switch per chat. Changes goal-run behaviour: decide before using it there.", "Capgemini, The Era of AI Yield (selective reasoning)", "idea"),
    ("Cap repeated tool calls in a chat", "A per-tool limit within one answer, so a small model cannot repeat the same search in a loop.", "Capgemini, The Era of AI Yield (tool-call quotas)", "idea"),
    ("Cache repeated tool results within a run", "The same library search or file read in one run returns the saved result instead of running again.", "Capgemini, The Era of AI Yield (caching)", "idea"),
    ("Benchmark hints in the model picker", "Show public benchmark scores next to each local model so choosing one is not guesswork.", "AI Lounge, Model Benchmarks", "idea"),
    ("Check library summaries against the paper", "A local scorer that rates whether a paper's summary stays faithful to its PDF, shown next to the summary.", "AI Lounge member repo shidbkid/faithful-eval", "idea"),
    ("Regression tests for the agent's tool calls", "Record which tools the agent calls on fixed tasks and flag changes after an app edit.", "AI Lounge member repo hidai25/eval-view", "idea"),
    ("Setting for Ollama's 8-bit KV cache", "OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0 roughly halve context memory (about 64k in the space 32k uses now); small quality cost, not measured here.", "This app's goal context sizing (2026-12-20)", "idea"),
    ("Goal runs size their context per round", "Grow after a round fills its context or trims history, shrink after two quiet rounds; only to sizes that fit the GPU.", "Built 2026-12-20", "done"),
    ("Model downloads with live progress", "Downloads run on the server; the Models tab shows progress, speed and time left.", "Built 2026-12-20", "done"),
    ("Folder pickers open in front of the window", "The app window opens the folder dialog itself.", "Built 2026-12-20", "done"),
]
_improve_lock = threading.Lock()


def improve_load():
    try:
        return json.loads(IMPROVE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        items = [{"id": f"i{n:03d}", "title": t, "detail": d, "source": s, "status": st, "note": "",
                  "created": datetime.now().isoformat(timespec="seconds")} for n, (t, d, s, st) in enumerate(IMPROVE_SEED, 1)]
        improve_save(items)
        return items


def improve_save(items):
    IMPROVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    IMPROVE_FILE.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")


def improve_change(body):
    """add {title, detail, source}, update {id, status?, note?, title?, detail?} or delete id."""
    with _improve_lock:
        items = improve_load()
        if body.get("add"):
            a = body["add"]
            if not (a.get("title") or "").strip():
                return {"error": "write a title"}
            items.append({"id": "i" + datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3], "title": a["title"].strip()[:300],
                          "detail": (a.get("detail") or "").strip()[:4000], "source": (a.get("source") or "you").strip()[:300],
                          "status": "idea", "note": "", "created": datetime.now().isoformat(timespec="seconds")})
        elif body.get("update"):
            u = body["update"]
            it = next((x for x in items if x["id"] == u.get("id")), None)
            if not it:
                return {"error": "no such idea"}
            if "status" in u:
                if u["status"] not in IMPROVE_STATUSES:
                    return {"error": "unknown status"}
                it["status"] = u["status"]
            for k, cap in (("note", 4000), ("title", 300), ("detail", 4000)):
                if k in u:
                    it[k] = str(u[k])[:cap]
            it["updated"] = datetime.now().isoformat(timespec="seconds")
        elif body.get("delete"):
            items = [x for x in items if x["id"] != body["delete"]]
        improve_save(items)
        return {"ok": True}


def app_changes(n=15):
    """This app's recent commits (its own git history), newest first."""
    try:
        r = subprocess.run(["git", "-C", str(HERE), "log", f"-{n}", "--date=short", "--format=%h\t%ad\t%s"],
                           capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [dict(zip(("hash", "date", "subject"), ln.split("\t", 2))) for ln in r.stdout.splitlines() if ln.count("\t") >= 2]
    except Exception:
        return []


_MAXCTX = {}


def model_max_ctx(model):
    """The longest context the model was built for (Ollama's model_info), or 0 if unknown."""
    if model not in _MAXCTX:
        v = 0
        try:
            info = json.loads(urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/show", json.dumps({"model": model}).encode(),
                                                                           {"Content-Type": "application/json"}), timeout=10).read()).get("model_info", {})
            v = int(info.get(f"{info.get('general.architecture', '')}.context_length") or 0)
        except Exception:
            return 0  # Ollama unreachable: ask again next time
        _MAXCTX[model] = v
    return _MAXCTX[model]


def need_mb(model, ctx, size=None):
    """GPU memory a model needs: weights + KV cache (~0.12 MB per context token for these models) + margin."""
    if size is None:
        try:
            size = next(m["size"] for m in get("/api/tags")["models"] if m["name"] == model) / 2**20
        except Exception:
            size = 8000
    return size * 1.05 + ctx * kv_mb_per_token(model) + 800


def on_gpu(model):
    try:
        return any(m["name"] == model and m.get("size_vram", 0) > 0 for m in get("/api/ps")["models"])
    except Exception:
        return False


def unload(model):
    try:
        urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode(),
                                                      {"Content-Type": "application/json"}), timeout=60).read()
    except Exception:
        pass


SMALL_MB = int(os.environ.get("BRIDGE_SMALL_MB", 9000))  # models up to ~9 GB (e.g. 12B at 4-bit) may use the CPU


def place_wait(model, device, ctx, emit, max_wait_min=None):
    """auto: run on the GPU; if another job (training) holds the GPU, wait for it rather than use the slow CPU.
    Esc in the app stops the wait. max_wait_min (option gpu_wait_min, 0 = no limit) falls back to the CPU."""
    try:
        size = next(m["size"] for m in get("/api/tags")["models"] if m["name"] == model) / 2**20
    except Exception:
        size = 8000
    big = size > SMALL_MB
    if device == "cpu" and big:
        emit({"type": "info", "text": f"{model} is a big model ({size / 1024:.0f} GB): big models run only on the GPU"})
        device = "auto"
    if device in ("gpu", "cpu"):
        return device == "gpu"
    if on_gpu(model):
        return True
    if not big and free_gpu_mb() < need_mb(model, ctx, size) - sum(
            m.get("size_vram", 0) / 2**20 for m in get("/api/ps")["models"] if m["name"] != model):
        return False  # small model and another job holds the GPU: the CPU is fine
    waited, t0 = 0, time.time()
    while True:
        # models of ours still loaded on the CPU or GPU are not 'another job': free them first
        try:
            for m in get("/api/ps")["models"]:
                if m["name"] != model:
                    unload(m["name"])
        except Exception:
            pass
        free, need = free_gpu_mb(), need_mb(model, ctx)
        if free >= need:
            unload(model)  # drop a CPU copy so Ollama reloads it on the GPU
            if waited:
                emit({"type": "info", "text": f"GPU free after {waited // 60} min: running on the GPU"})
            return True
        if max_wait_min and not big and time.time() - t0 > max_wait_min * 60:
            emit({"type": "info", "text": f"GPU still busy after {max_wait_min} min: running on the CPU (slow)"})
            return False
        if waited % 60 == 0:
            emit({"type": "info", "text": f"waiting for the GPU: {free / 1024:.1f} GB free, {need / 1024:.1f} GB needed "
                  "(another job is using it). Esc to stop, or choose cpu in the footer."})
        time.sleep(15)
        waited += 15


LEVELS = {  # thinking levels: how much the model must read and reason before answering
    "fast": {"think": False, "min_reads": 0, "tools": True, "concise": True}, # for surgical edits and quick tasks
    "lean": {"think": False, "min_reads": 0, "tools": False},   # agentic-law's winner: retrieve once, answer once
    "standard": {"think": None, "min_reads": 0, "tools": True},
    "deep": {"think": True, "min_reads": 3, "tools": True, "premise": True},
    "exhaustive": {"think": True, "min_reads": 6, "tools": True, "premise": True, "review": True},
}
READ_TOOLS = {"paper_reader", "read_paper", "read_file", "search_papers", "search_files", "atlas_collection", "atlas_ask", "kg_query", "browser_open", "browser_read"}
PREMISE = ("Before answering, check whether the question rests on a premise the sources contradict or do not support; "
           "if so, say so first.")


def lean_context(question, opts):
    """Retrieve once (multi-query fusion over the library and folders), compress, and put it in the prompt."""
    qs = [question] + [w for w in re.split(r"[?;]|\band\b", question) if len(w.split()) > 2][:3]
    hits = rag.search_multi(store.papers, qs, 8)
    if store.folders:
        hits += rag.search_multi(store.files, qs, 5)
    hits = rag.edge_order(rag.compress(hits, question))
    return "Sources retrieved for this question (cite by id; say if they do not answer it):\n\n" + rag.fmt_hits(hits, 900, question)


def build_system(opts, sk, level):
    system = (opts["role_system"] + "\n\n" if opts.get("role_system") else "") + SYSTEM + "\n\nSkills (load one with use_skill(name) when a task fits):\n" + skillmod.menu(sk)
    for name in opts.get("skills") or []:
        if name in sk:
            system += f"\n\nActive skill '{name}' (follow it):\n{sk[name]['body']}"
    system += "\n\n" + guard.describe(opts.get("project"))
    if opts.get("code"):
        try:
            system += "\n\n" + workbench.brief(opts)
        except Exception as e:
            print("hardware brief:", e, flush=True)
    mem = memory.prompt_block(query=opts.get("_question", ""))
    if mem:
        system += "\n\n" + mem
    notes = NOTES.read_text(encoding="utf-8").strip() if NOTES.exists() else ""
    if notes:
        system += "\n\nPinned notes from the user (always keep in mind):\n" + notes
    if level.get("premise"):
        system += "\n\n" + PREMISE
    if level.get("min_reads"):
        system += f"\n\nThoroughness: search and read at least {level['min_reads']} sources (papers, files or pages) before your final answer."
    if opts.get("concise"):
        system += "\n\nAnswer briefly: the answer first, then only the evidence needed."
    if opts.get("extra_system"):
        system += "\n\n" + opts["extra_system"]
    system += "\n\n" + (web.RULES if web.online() and not opts.get("offline") and not workbench.OFFLINE else web.OFFLINE_RULE)
    lang = opts.get("_lang")
    if lang in rag.LANG_RULE:  # last, so it is the freshest instruction (multilingual RAG drifts back to English)
        system += "\n\n" + rag.CROSS_LINGUAL + "\n" + rag.LANG_RULE[lang]
    return system


IDLE_S = int(os.environ.get("BRIDGE_IDLE_S", 300))  # no token for this long = stuck
BUDGET_MIN = {"lean": 5, "standard": 30, "deep": 90, "exhaustive": 180}


NO_THINK = set()  # models that refused "think" once: it is not sent to them again


def ollama_open(req, timeout=None):
    """POST /api/chat; on a 400 show Ollama's own message, and retry without thinking/tools if the model lacks them."""
    if req.get("model") in NO_THINK and req.get("think") is not None:
        req = dict(req)
        req.pop("think")
    for _ in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                 {"Content-Type": "application/json"}), timeout=timeout or IDLE_S)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")
            if "think" in msg.lower() and req.get("think") is not None:
                NO_THINK.add(req.get("model"))
                req = dict(req); req.pop("think")
            elif "tool" in msg.lower() and req.get("tools"):
                req = dict(req, tools=[])
            else:
                raise RuntimeError(f"Ollama said: {msg[:500]}") from None
    raise RuntimeError("Ollama refused the request")


def auto_ctx(msgs, reply=3000):
    """Context just big enough for the conversation plus room for tool results and the reply (power of two, 4k-64k)."""
    need = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs) / 3.2 + reply + 6000
    c = 4096
    while c < need and c < 65536:
        c *= 2
    return c


def gpu_room(model):
    """GPU memory this model may use: free memory plus what our own loaded models hold."""
    try:
        ours = sum(m.get("size_vram", 0) / 2**20 for m in get("/api/ps")["models"])
    except Exception:
        ours = 0
    return free_gpu_mb() + ours


def max_fit_ctx(model):
    room, c = gpu_room(model), 8192
    while c < 131072 and need_mb(model, c * 2) <= room:
        c *= 2
    return c


CJK_CHARS = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def text_tokens(s):
    """Rough token count: ~3.2 characters per token for English and code, but ~1.3 tokens per Chinese character
    (the old chars/3.2 guess undercounted Chinese about 4x, so Chinese conversations overflowed the context)."""
    cjk = len(CJK_CHARS.findall(s))
    return (len(s) - cjk) / 3.2 + cjk * 1.3


def est_tokens(msgs, tools=()):
    return sum(text_tokens(json.dumps(m, ensure_ascii=False)) for m in msgs) + len(json.dumps(list(tools))) / 3.2


def fit_history(msgs, ctx, tools=(), reply=2500):
    """Keep the request inside the context. If Ollama has to cut a too-long prompt it drops the oldest messages,
    the user's question with them, and Qwen's template then fails ('no user query found in messages')."""
    budget = ctx - reply
    if est_tokens(msgs, tools) <= budget:
        return False  # True means history was trimmed to fit (goal runs grow their context after that)
    for keep, cut in ((4, 1500), (2, 800), (1, 400), (0, 300)):
        if est_tokens(msgs, tools) <= budget:
            return True
        shrink_history(msgs, keep_last=keep, cut=cut)
    # still too long: cut the newest tool results too, longest first
    for i in sorted((i for i, m in enumerate(msgs) if m.get("role") == "tool"), key=lambda i: -len(msgs[i]["content"])):
        if est_tokens(msgs, tools) <= budget:
            return True
        c = msgs[i]["content"]
        msgs[i] = dict(msgs[i], content=c[:1200] + f"\n[... cut from {len(c)} chars: the context is {ctx} tokens; read a smaller part]")
    return True


def shrink_history(msgs, keep_last=4, cut=1500):
    """Shorten old tool results (keep the last few whole) so the conversation fits without a bigger context."""
    tool_idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]
    for i in (tool_idx[:-keep_last] if keep_last else tool_idx):
        c = msgs[i]["content"]
        if len(c) > cut:
            msgs[i] = dict(msgs[i], content=c[:cut] + f"\n[... shortened from {len(c)} chars to save context; call the tool again if needed]")


ROUTES = [  # extra tool groups, sent only when the conversation needs them (every tool schema costs prompt tokens)
    (re.compile(r"atlas|online|recent|new papers|latest|arxiv|openalex|semantic scholar|literature|survey|related work|collection", re.I), atlas.TOOLS),
    (re.compile(r"graph|kg_|knowledge|node|edge|relation", re.I), kg.TOOLS),
    (re.compile(r"timer|schedule|remind|later|tonight|tomorrow|every \d|in \d+ ?(m|h|min|hour)|overnight", re.I), tasks.TOOLS),
]


def route_tools(messages, opts, level):
    text = " ".join(m.get("content", "") for m in messages[-4:] if m.get("role") == "user") + " " + " ".join(opts.get("skills") or [])
    if level.get("min_reads", 0) >= 6 or opts.get("all_tools"):
        return atlas.TOOLS + kg.TOOLS + tasks.TOOLS
    out = []
    for rx, group in ROUTES:
        if rx.search(text) or any(m.get("tool_name", "").startswith(group[0]["function"]["name"].split("_")[0]) for m in messages):
            out += group
    return out


def _guarded(r, flag):
    """Yield the stream's lines; if the model is silent for IDLE_S seconds the socket times out: set the flag and stop."""
    try:
        for line in r:
            yield line
    except (TimeoutError, OSError):
        flag["v"] = True


MONITOR_EVERY = int(os.environ.get("BRIDGE_MONITOR_EVERY", 5))
MONITORS = [
    ("progress auditor", "Judge only whether the agent is still gaining new information. Repeated searches with reworded queries, "
     "re-reading the same files, or retrying a failing action without change mean it is circling."),
    ("goal auditor", "Judge only whether the recent steps move towards the user's goal. Steps that drift off the goal, or polish "
     "without finishing, mean it is circling; steps that gather what the final answer needs mean progressing."),
]


def monitor(model, user_msgs, msgs, emit, opts):
    """Several monitor agents (same loaded model, no reload) review a compact trail; majority decides. If circling, their
    advice is given to the agent as a note."""
    goal = next((m["content"] for m in reversed(user_msgs) if m.get("role") == "user"), "")[:1500]
    trail = []
    for m in msgs[-16:]:  # short trail: the CPU checker reads ~1k tokens, not ~2.3k (72 s -> ~30 s)
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function", {})
                trail.append(f"CALL {f.get('name')} {json.dumps(f.get('arguments'), ensure_ascii=False)[:120]}")
            if m.get("content"):
                trail.append("SAYS " + m["content"][:120].replace("\n", " "))
        elif m.get("role") == "tool":
            trail.append(f"RESULT {m.get('tool_name')}: " + m["content"][:100].replace("\n", " "))
    votes, advice = [], []
    other = opts.get("monitor_model") or os.environ.get("BRIDGE_MONITOR_MODEL", "gemma4-12b:latest")
    # the agent's own model (on the GPU, fast) checks first; the other model (CPU, slow) only confirms a "circling" vote
    for i, (name, rule) in enumerate(list(reversed(MONITORS[: int(opts.get("monitors") or 2)]))):
        mm = model if i == 0 else other
        if i > 0 and votes and votes[0] != "circling":
            break
        if mm != model and mm not in [m["name"] for m in get("/api/tags")["models"]]:
            mm = model
        q = (f"You are the {name} watching another AI agent work. {rule}\nUser goal:\n{goal}\n\nRecent steps:\n" + "\n".join(trail[-30:])
             + '\n\nReply with JSON only: {"status": "progressing" or "circling", "advice": "one sentence telling the agent what to do next"}')
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/chat", json.dumps({
                "model": mm, "messages": [{"role": "user", "content": q}], "stream": False, "think": False,
                "format": "json", "keep_alive": os.environ.get("BRIDGE_KEEP_ALIVE", "30m"),
                "options": {"num_ctx": 4096 if mm != model else (opts.get("_ctx") or 16384), "num_predict": 120, "temperature": 0,
                            **({"num_gpu": 0} if mm != model else {})}}).encode(),
                {"Content-Type": "application/json"}), timeout=600 if mm != model else 120).read())
            v = json.loads(r["message"]["content"])
            votes.append(v.get("status", "progressing"))
            advice.append(f"{name} ({mm}): {v.get('advice', '')}")
        except Exception as e:
            emit({"type": "info", "text": f"monitor {name} ({mm}) failed: {type(e).__name__}"})
            votes.append("progressing")
    status = "circling" if votes and all(v == "circling" for v in votes) else "progressing"
    emit({"type": "info", "text": f"monitors: {', '.join(votes)} -> {status}"})
    note = ("Note from the monitor agents: you seem to be going in circles. " + " ".join(advice)
            + " Change approach now, or give your final answer if you have enough.") if status == "circling" else ""
    return status, note


def suspicion(msgs, window=10):
    """Cheap code-level signal of circling: share of recent tool calls that repeat an earlier call's tool and main
    argument (case/space-insensitive), plus results seen before. 0 = all new, 1 = all repeats."""
    calls, results = [], []
    for m in msgs[-2 * window:]:
        for c in m.get("tool_calls") or []:
            f = c.get("function", {})
            a = f.get("arguments") or {}
            key = next((str(a[k]) for k in ("query", "path", "id", "term", "command", "url") if a.get(k)), json.dumps(a)[:80])
            calls.append((f.get("name"), re.sub(r"\W+", " ", key.lower()).strip()[:60]))
        if m.get("role") == "tool":
            results.append(hash(m["content"][:2000]))
    if len(calls) < 4:
        return 0.0
    rep_calls = sum(1 for i, c in enumerate(calls) if c in calls[:i]) / len(calls)
    rep_res = (sum(1 for i, r in enumerate(results) if r in results[:i]) / len(results)) if results else 0
    return max(rep_calls, rep_res)


_QC_CALL = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.S)
_QC_PARAM = re.compile(r"<parameter=([\w.\-]+)>(.*?)</parameter>", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def text_tool_calls(text, names):
    """Tool calls written as text: Qwen3-Coder's <function=NAME><parameter=P>value</parameter></function>, or
    <tool_call>{"name": ..., "arguments": {...}}</tool_call>. Only tools offered in this request (names: tool name ->
    its parameter schema), with each value read as the type the schema gives (a query stays text, a page a number)."""
    calls = []
    for name, inner in _QC_CALL.findall(text):
        if name in names:
            args = {}
            for k, v in _QC_PARAM.findall(inner):
                v = v.strip()
                typ = ((names.get(name) or {}).get(k) or {}).get("type") if isinstance(names, dict) else None
                try:
                    if typ == "string":
                        args[k] = v
                    elif typ in ("integer", "number", "boolean", "array", "object"):
                        args[k] = json.loads(v)
                    else:
                        args[k] = json.loads(v) if (v[:1] in "[{" or v in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?", v)) else v
                except ValueError:
                    args[k] = v
            calls.append({"function": {"name": name, "arguments": args}})
    if not calls:
        for raw in _JSON_CALL.findall(text):
            try:
                d = json.loads(raw)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get("name") in names:
                calls.append({"function": {"name": d["name"], "arguments": d.get("arguments") or {}}})
    return calls


USAGE = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "last_ctx_used": 0, "last_ctx": 0}  # every Ollama request, app-wide
_usage_lock = threading.Lock()


def note_usage(d, ctx=0):
    """Count one finished Ollama request (Ollama reports exact token counts); goal runs read the deltas per round."""
    with _usage_lock:
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += int(d.get("prompt_eval_count") or 0)
        USAGE["output_tokens"] += int(d.get("eval_count") or 0)
        if ctx:
            USAGE["last_ctx_used"], USAGE["last_ctx"] = int(d.get("prompt_eval_count") or 0) + int(d.get("eval_count") or 0), int(ctx)


def resolve_pdf(ref):
    """Library or arXiv id -> its PDF in the library, or ''."""
    r = store.records.get(ref) or next((v for k, v in store.records.items() if ref.lower() in k.lower()), None)
    return r.get("library_pdf") if r and r.get("library_pdf") and Path(r["library_pdf"]).exists() else ""


def installed_models():
    try:
        return [m["name"] for m in get("/api/tags")["models"]]
    except Exception:
        return []


def resolve_model(model, emit=None):
    """Use the chosen model if Ollama has it; else the default, else the first installed one (and say so)."""
    have = installed_models()
    if not have or model in have or (":" not in model and model + ":latest" in have):
        return model
    pick = DEFAULT_MODEL if DEFAULT_MODEL in have else have[0]
    if emit:
        emit({"type": "info", "text": f"{model} is not installed in Ollama; using {pick}. Pick another in the model menu or the Models tab."})
    return pick


def chat(body, emit):
    opts = body.get("options", {})
    model = body["model"] = resolve_model(body["model"], emit)
    cid = body.get("chat_id") or ""
    if cid:
        with INBOX_LOCK:
            INBOX.setdefault(cid, [])
    if "loading" in WARM.values():  # a model is being loaded in the background: wait, so the room and context are judged right
        emit({"type": "info", "text": "waiting for the model to finish loading…"})
        t_w = time.time()
        while "loading" in WARM.values() and time.time() - t_w < 300:
            time.sleep(0.3)
    auto = str(opts.get("ctx") or "auto") == "auto"
    ctx = 16384 if auto else int(opts["ctx"])
    level = dict(LEVELS.get(opts.get("level") or "standard", LEVELS["standard"]))
    think = opts.get("think") if level["think"] is None else level["think"]
    if auto:  # one fixed size per model, so Ollama never reloads the model because the context changed
        loaded = [m for m in get("/api/ps")["models"] if m["name"] == model]
        ctx = loaded[0].get("context_length") or 16384 if loaded else min(32768, max_fit_ctx(model))
        if loaded and ctx < 16384:  # loaded small while the GPU was crowded: grow it if there is room now (one reload)
            room = free_gpu_mb() + loaded[0].get("size_vram", 0) / 2**20
            if need_mb(model, 32768) <= room:
                ctx = 32768
            elif need_mb(model, 16384) <= room:
                ctx = 16384
    if auto and not on_gpu(model):  # shrink an automatic context (down to 8k) so the model fits the free GPU memory
        room = free_gpu_mb() + sum(m.get("size_vram", 0) / 2**20 for m in get("/api/ps")["models"] if m["name"] != model)
        while ctx > 8192 and need_mb(model, ctx) > room:
            ctx //= 2
    gpu = place_wait(model, opts.get("device", "auto"), ctx, emit, int(opts.get("gpu_wait_min") or 0))
    emit({"type": "info", "text": f"{model} on {'GPU' if gpu else 'CPU'} · context {ctx}{' (auto)' if auto else ''} · level {opts.get('level') or 'standard'}"})
    opts["model"] = model
    sk = skillmod.load()
    use_tools = level["tools"] and opts.get("tools", True)
    use_web = web.online() and not opts.get("offline") and not workbench.OFFLINE
    tools = (BUILTIN + reader.TOOLS + study.TOOLS + (web.TOOLS if use_web else []) + discover.TOOLS + library_graph.TOOLS + [SKILL_TOOL] + memory.TOOLS + tasks.TOOLS + [t for t in route_tools(body["messages"], opts, level) if t not in tasks.TOOLS] + (browser.TOOLS if opts.get("browser") else [])
             + (CODE_TOOLS + workbench.TOOLS + [SELF_TOOL] if opts.get("code") else []) + (goals.TOOLS if opts.get("_goal") else [])
             + ([CLAUDE_TOOL] if opts.get("claude") else []) + hub.ollama_tools()) if use_tools else []
    opts["_emit"] = emit
    opts["_session"] = f"goal-{opts['_goal']}" if opts.get("_goal") else (cid or "default")  # whose terminal / Python session
    last_user = next((m.get("content") or "" for m in reversed(body["messages"]) if m.get("role") == "user"), "")
    opts["_lang"] = opts.get("lang") if opts.get("lang") not in (None, "", "auto", "en") else ("" if opts.get("lang") == "en" else rag.lang_of(last_user))
    opts["_question"] = last_user[:2000]
    if not opts.get("_goal") and not opts.get("unattended") and last_user:
        try:  # learn the user over time (language, topics, depth, skills); local file, no model call
            memory.observe(last_user[:4000], rag.lang_of(last_user), opts.get("level", ""), opts.get("skills") or [])
        except Exception as e:
            print("profile:", e, flush=True)
    msgs = [{"role": "system", "content": build_system(opts, sk, level)}] + body["messages"]
    if opts.get("_lang") in rag.LANG_NUDGE and msgs[-1].get("role") == "user" and isinstance(msgs[-1].get("content"), str):
        msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + rag.LANG_NUDGE[opts["_lang"]])  # a copy: history keeps the user's words
    if (not level["tools"] or opts.get("preload", True)) and body["messages"] and body["messages"][-1]["role"] == "user" and len(body["messages"][-1]["content"]) < 4000:
        ctxt = lean_context(body["messages"][-1]["content"], opts)
        emit({"type": "tool_result", "name": "retrieved sources (lean)", "text": ctxt[:4000]})
        msgs.insert(-1, {"role": "system", "content": ctxt})
    base = len(msgs)  # this turn's new messages start here (the app's history already has the user's question)
    reads, nudged = 0, 0
    # Fluid step budget: keep going while the model makes progress; a high ceiling per level is only a safety net.
    # Stops early on loops (the same call repeated) or runs of failing calls, then asks for the final answer.
    ceiling = int(opts.get("max_steps") or {"lean": 2, "standard": 40, "deep": 80, "exhaustive": 150}.get(opts.get("level") or "standard", 40))
    seen_calls, fails, finishing = {}, 0, False
    t_start, budget = time.time(), float(opts.get("max_minutes") or BUDGET_MIN.get(opts.get("level") or "standard", 30))
    seen_results, stale, retries, circling = set(), 0, 0, 0
    bad = {"n": 0}  # malformed tool calls so far
    mon = {}  # background circling check: {"running"} -> {"done", "result"}
    opts["_ctx"] = ctx
    tried, model_t0 = [model], time.time()
    switch_after = float(opts.get("switch_after_min") or min(8.0, budget / 3))
    step = -1
    while True:
        step += 1
        for it in take_inbox(cid):  # instructions typed while the agent worked: read them now
            msgs.append({"role": "user", "content": "[New message from the user, typed while you were working. Take it into account "
                         "now: it may add to or change the task.]\n" + it["text"]})
            emit({"type": "inject", "id": it.get("id"), "text": it["text"]})
        if not finishing and (time.time() - t_start) / 60 > budget:
            finishing = True
            emit({"type": "info", "text": f"time budget of {budget:.0f} min used: asking for the final answer"})
            msgs.append({"role": "user", "content": "Time is up. Stop using tools and give your final answer from what you have found, marking anything unchecked [UNVERIFIED]."})
        if (not finishing and step and time.time() - model_t0 > 60 * switch_after and suspicion(msgs) >= 0.3):
            sw = switch_model(model, tried, f"{switch_after:.0f} min on one model with repetitive steps", msgs, emit, opts)
            model_t0 = time.time()
            if sw:
                model, ctx, gpu = sw
                stale, circling = 0, 0
                seen_calls.clear()
        if step >= ceiling and not finishing:
            finishing = True
            emit({"type": "info", "text": f"{step} tool steps used: asking for the final answer"})
            msgs.append({"role": "user", "content": "Stop using tools now and give your final answer from what you have found."})
        if step >= ceiling + 2:
            break
        if not gpu and opts.get("device", "auto") != "cpu" and step and free_gpu_mb() >= need_mb(model, ctx):
            unload(model)
            gpu = True
            emit({"type": "info", "text": "the GPU became free: moving to the GPU"})
        if fit_history(msgs, ctx, tools if not finishing else []) and opts.get("_goal"):
            opts["_ctx_trimmed"] = True  # goal runs: this round outgrew its context (see goal_context)
        req = {"model": model, "messages": msgs, "stream": True, "tools": [] if finishing else tools,
               "keep_alive": os.environ.get("BRIDGE_KEEP_ALIVE", "30m"), **({"think": bool(think)} if think is not None else {}),
               "options": {"num_ctx": ctx, **({} if gpu else {"num_gpu": 0})}}
        try:
            r = ollama_open(req)
        except RuntimeError as e:
            if "no user query" in str(e) and retries < 2:  # the prompt was cut anyway: shrink harder and retry once
                retries += 1
                emit({"type": "info", "text": "the conversation outgrew the context; shortening old tool results and retrying"})
                fit_history(msgs, ctx // 2, tools)
                if opts.get("_goal"):
                    opts["_ctx_trimmed"] = True
                continue
            raise
        except (TimeoutError, OSError) as e:
            retries += 1
            emit({"type": "info", "text": f"no answer from the model for {IDLE_S} s; " + ("retrying" if retries < 2 else "giving up")})
            if retries < 2:
                continue
            sw = switch_model(model, tried, "it stopped responding", msgs, emit, opts)
            if sw:
                model, ctx, gpu = sw
                retries, model_t0 = 0, time.time()
                continue
            emit({"type": "error", "text": "The model stopped responding (watchdog)."})
            emit({"type": "done", "messages": msgs[base:]})
            return ""
        content, calls = [], []
        silent = {"v": False}
        n_bad = bad["n"]
        for line in _guarded(r, silent):
            d = json.loads(line)
            if "error" in d:
                if "invalid arguments" in d["error"] or "valid JSON" in d["error"]:
                    bad["n"] += 1
                    tool = (d["error"].split('tool "') + ['"'])[1].split('"')[0] or "the tool"
                    if content:
                        msgs.append({"role": "assistant", "content": "".join(content)})
                    if bad["n"] <= 2:
                        emit({"type": "info", "text": f"the model wrote broken arguments for {tool}; asking it to call again with valid JSON"})
                        msgs.append({"role": "user", "content": f"Your call to {tool} had arguments that are not valid JSON, so it did not run. "
                                     "Call it again with valid JSON (double-quoted keys and strings, no comments, no trailing commas), "
                                     "keep the arguments short, or continue without that tool."})
                    else:
                        emit({"type": "info", "text": f"broken tool arguments again; asking for the answer without tools"})
                        msgs.append({"role": "user", "content": "Tool calls keep failing to parse. Stop using tools and give your final answer now."})
                        finishing = True
                    content, calls = [], []
                    r.close()
                    break
                emit({"type": "error", "text": d["error"]})
                return ""
            m = d.get("message", {})
            if m.get("thinking"):
                emit({"type": "thinking", "text": m["thinking"]})
            if m.get("content"):
                content.append(m["content"])
                emit({"type": "token", "text": m["content"]})
            calls += m.get("tool_calls") or []
            if d.get("done"):
                note_usage(d, ctx)
                if opts.get("_goal") and ctx:  # goal runs: peak share of the context this round used (see goal_context)
                    used = int(d.get("prompt_eval_count") or 0) + int(d.get("eval_count") or 0)
                    opts["_ctx_frac"], opts["_ctx_size"] = max(opts.get("_ctx_frac", 0.0), used / ctx), ctx
                pe, pd, ld = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0) / 1e9, d.get("load_duration", 0) / 1e9
                emit({"type": "stats", "text": f"read {pe} tokens in {pd:.1f}s · wrote {d.get('eval_count', 0)} tokens at "
                      f"{d.get('eval_count', 0) / max(d.get('eval_duration', 1) / 1e9, 1e-9):.1f}/s · load {ld:.1f}s · total {d.get('total_duration', 0) / 1e9:.1f}s"})
        if not calls and tools and not finishing and ("<function=" in "".join(content) or "<tool_call>" in "".join(content)):
            txt = "".join(content)
            tc = text_tool_calls(txt, {t.get("function", {}).get("name"): (t.get("function", {}).get("parameters") or {}).get("properties") or {} for t in tools})
            if tc:  # Ollama did not parse them (seen with qwen3-coder:30b when it leaves out the opening <tool_call>)
                calls = tc
                clean = re.split(r"<tool_call>|<function=", txt)[0].strip()
                content = [clean] if clean else []
                emit({"type": "reset_answer"})
                if clean:
                    emit({"type": "token", "text": clean})
                emit({"type": "info", "text": f"the model wrote {len(tc)} tool call(s) as text; running them"})
        if bad["n"] > n_bad:  # malformed tool call: the note is in msgs, run the step again
            continue
        if silent["v"]:
            retries += 1
            emit({"type": "info", "text": f"the model went silent for {IDLE_S} s mid-answer; " + ("retrying the step" if retries < 2 else "stopping")})
            if retries < 2:
                emit({"type": "reset_answer"})
                continue
            sw = switch_model(model, tried, "it went silent mid-answer", msgs, emit, opts)
            if sw:
                model, ctx, gpu = sw
                retries, model_t0 = 0, time.time()
                emit({"type": "reset_answer"})
                continue
            emit({"type": "error", "text": "The model stopped responding (watchdog)."})
            emit({"type": "done", "messages": msgs[base:]})
            return "".join(content)
        if mon.get("done"):  # a background check finished: apply its verdict now
            status, note = mon.pop("result")
            mon.clear()
            if status == "circling":
                circling += 1
                sw = switch_model(model, tried, "the monitors saw it going in circles", msgs, emit, opts)
                if sw:
                    model, ctx, gpu = sw
                    circling, stale, model_t0 = 0, 0, time.time()
                    seen_calls.clear()
                else:
                    msgs.append({"role": "user", "content": note})
                if circling >= 2:
                    finishing = True
                    emit({"type": "info", "text": "monitors: still going in circles: asking for the final answer"})
        if (calls and not finishing and opts.get("monitor", True) and not mon and step
                and (suspicion(msgs) >= 0.4 or step % (2 * MONITOR_EVERY) == 0)):
            mon["running"] = True
            snap = list(msgs)

            def _bg(snap=snap):
                try:
                    mon["result"] = monitor(model, body["messages"], snap, emit, opts)
                except Exception as e:
                    mon["result"] = ("progressing", "")
                    try:
                        emit({"type": "info", "text": f"monitor error {type(e).__name__}"})
                    except Exception:
                        pass  # the page went away; the chat itself notices at its next step
                mon["done"] = True
            threading.Thread(target=_bg, daemon=True).start()
        if not calls and not "".join(content).strip() and think:  # thought but never answered: ask for the answer
            emit({"type": "info", "text": "the model only thought; asking it for the answer"})
            think = False
            continue
        msgs.append({"role": "assistant", "content": "".join(content), **({"tool_calls": calls} if calls else {})})
        if not calls:
            if use_tools and reads < level.get("min_reads", 0) and nudged < 2:  # force it to read more
                nudged += 1
                emit({"type": "info", "text": f"level asks for {level['min_reads']} sources read; {reads} so far: reading more"})
                msgs.append({"role": "user", "content": f"Before answering, read more: you have used {reads} sources; "
                             f"this level needs at least {level['min_reads']}. Search and read further, then answer again."})
                emit({"type": "reset_answer"})
                continue
            if INBOX.get(cid):  # the user added instructions while this answer was written: handle them in this turn
                emit({"type": "info", "text": "new instructions arrived while answering: continuing with them"})
                continue
            final = "".join(content)
            if level.get("review") and final:
                emit({"type": "info", "text": "self-review: checking claims against the sources"})
                emit({"type": "reset_answer"})
                msgs.append({"role": "user", "content": "Review your answer: check every claim and number against the sources "
                             "you read above; remove or mark [UNVERIFIED] anything unsupported; then give the corrected final answer only."})
                rr = ollama_open(dict(req, messages=msgs, tools=[]))
                out = []
                for line in rr:
                    m = json.loads(line).get("message", {})
                    if m.get("content"):
                        out.append(m["content"])
                        emit({"type": "token", "text": m["content"]})
                final = "".join(out)
                msgs.append({"role": "assistant", "content": final})
            emit({"type": "done", "messages": msgs[base:]})
            return final
        for c in calls:
            f = c.get("function", {})
            args = f.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            emit({"type": "tool_call", "name": f.get("name"), "args": args})
            key = f.get("name", "") + json.dumps(args, sort_keys=True)
            seen_calls[key] = seen_calls.get(key, 0) + 1
            if seen_calls[key] >= 3:
                res = "You already made this exact call twice; its result is above. Do something different or give your answer."
                if seen_calls[key] >= 4 and not finishing:
                    sw = switch_model(model, tried, "it repeated the same call 4 times", msgs, emit, opts)
                    if sw:
                        model, ctx, gpu = sw
                        model_t0 = time.time()
                        seen_calls.clear()
                    else:
                        finishing = True
                        emit({"type": "info", "text": "the model is repeating itself: asking for the final answer"})
            else:
                res = run_tool(f.get("name"), args, opts)
            fails = fails + 1 if res.startswith(("Tool error", "No such", "Refused", "Not a folder", "That path")) else 0
            if fails >= 5 and not finishing:
                sw = switch_model(model, tried, "five failing tool calls in a row", msgs, emit, opts)
                if sw:
                    model, ctx, gpu = sw
                    fails, model_t0 = 0, time.time()
                else:
                    finishing = True
                    emit({"type": "info", "text": "five failing tool calls in a row: asking for the final answer"})
            if f.get("name") in READ_TOOLS:
                reads += 1
            emit({"type": "tool_result", "name": f.get("name"), "text": res[:4000]})
            h = hash(res[:4000])
            stale = stale + 1 if h in seen_results else 0
            seen_results.add(h)
            if stale >= 4 and not finishing:
                sw = switch_model(model, tried, "4 tool results in a row brought nothing new", msgs, emit, opts)
                if sw:
                    model, ctx, gpu = sw
                    stale, model_t0 = 0, time.time()
                else:
                    finishing = True
                    emit({"type": "info", "text": "no new information in the last 4 tool results: asking for the final answer"})
            msgs.append({"role": "tool", "content": res[:int(opts.get("tool_chars") or 8000)], "tool_name": f.get("name")})
    emit({"type": "error", "text": "Stopped after the maximum number of tool steps."})
    emit({"type": "done", "messages": msgs[base:]})
    return ""


def load_harnesses():
    out = {}
    for f in sorted((HERE / "harnesses").glob("*.json")):
        h = json.loads(f.read_text(encoding="utf-8"))
        out[h["name"]] = h
    return out


def run_harness(body, emit):
    """Run a harness: each phase is a fresh agent turn with its own skill; earlier phase outputs fill {name} slots."""
    h = load_harnesses()[body["harness"]]
    vals = {"task": body["task"]}
    final = ""
    for i, ph in enumerate(h["phases"], 1):
        emit({"type": "phase", "text": f"phase {i}/{len(h['phases'])}: {ph['name']}" + (f" (skill {ph['skill']})" if ph.get("skill") else "")})
        prompt = ph["prompt"]
        for k, v in vals.items():
            prompt = prompt.replace("{" + k + "}", v[:6000])
        opts = dict(body.get("options", {}))
        if h.get("level") and opts.get("level", "standard") in ("standard", "lean"):
            opts["level"] = h["level"]
        opts["skills"] = [ph["skill"]] if ph.get("skill") else []
        opts["extra_system"] = f"You are running phase '{ph['name']}' of the '{h['name']}' harness. Do only this phase."
        out = chat({"model": body["model"], "messages": [{"role": "user", "content": prompt}], "options": opts},
                   lambda ev: emit(ev) if ev["type"] != "done" else None) or ""
        if not out.strip():
            emit({"type": "info", "text": f"phase {ph['name']} returned nothing: retrying once"})
            out = chat({"model": body["model"], "messages": [{"role": "user", "content": prompt + "\n\n(Your previous attempt returned nothing. Be brief and finish this phase.)"}], "options": opts},
                       lambda ev: emit(ev) if ev["type"] != "done" else None) or f"[phase {ph['name']} produced no output]"
        vals[ph["name"]] = out
        final = out
    emit({"type": "done", "messages": [{"role": "user", "content": f"[harness {h['name']}] {body['task']}"},
                                       {"role": "assistant", "content": final}]})


def unload_all(keep=None):
    for m in get("/api/ps")["models"]:
        if m["name"] != keep:
            urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", json.dumps(
                {"model": m["name"], "keep_alive": 0}).encode(), {"Content-Type": "application/json"}), timeout=60).read()


def pick_folder():
    return plat.pick_folder()


# ---------------- background indexing ----------------
def build_index(with_pdfs=False):
    def prog(s):
        STATE["index"] = s
    STATE["index"] = "loading paper library"
    n, c = store.load_library(with_pdfs=with_pdfs, progress=prog)
    STATE["index"] = f"library: {n} papers, {c} PDF parts"
    if store.folders:
        f = store.index_folders(progress=prog)
        STATE["index"] += f"; folders: {f} files"


# ---------------- http ----------------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _host_ok(self):
        return (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]") in ("127.0.0.1", "localhost", "::1")

    def _origin_ok(self):
        """Only this app's own page, a browser extension, or a non-browser tool (no Origin header) may POST.
        A website open in your browser sends its own Origin and is refused."""
        if not self._host_ok():
            return False
        o = self.headers.get("Origin")
        if not o:
            return True
        if o.startswith(("chrome-extension://", "extension://", "moz-extension://")):
            return True
        return o in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}")

    def send(self, code, obj, ctype="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if not self._host_ok():
            return self.send(403, {"error": "wrong host"})
        if u.path == "/api/ext/ping":
            f = guard.LIBRARY / "papers.jsonl"
            return self.send(200, {"ok": True, "app": "Local Research Bridge", "library": str(guard.LIBRARY),
                                   "papers": sum(1 for _ in f.open(encoding="utf-8")) if f.exists() else 0})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/improvements":
            return self.send(200, {"items": improve_load(), "statuses": IMPROVE_STATUSES, "changes": app_changes()})
        if u.path == "/api/ollama/downloads":
            return self.send(200, sorted(DOWNLOADS.values(), key=lambda d: -d["started"]))
        if u.path == "/api/warm":
            return self.send(200, {"state": WARM.get(q.get("model", ""), "")})
        if u.path == "/api/mdfiles":
            folder = guard.project_folder(q.get("project", ""))
            return self.send(200, {"folder": folder or "", "files": md_files(folder) if folder and Path(folder).is_dir() else []})
        if u.path == "/api/mdfile":
            folder = guard.project_folder(q.get("project", ""))
            if not folder:
                return self.send(200, {"error": "no such project"})
            base_dir = Path(folder).resolve()
            p = (base_dir / q.get("rel", "")).resolve()
            if (base_dir not in p.parents or guard.blocked(str(p)) or p.suffix.lower() not in MD_EXT or not p.is_file()):
                return self.send(200, {"error": "not a Markdown file in this project"})
            return self.send(200, {"text": p.read_text(encoding="utf-8", errors="replace")[:500000], "path": str(p)})
        if u.path == "/api/papers":
            if q.get("q"):
                seen, out = set(), []
                for h in store.papers.search(q["q"], 60):
                    if h["id"] not in seen:
                        seen.add(h["id"])
                        out.append(h["id"])
                recs = [store.records[i] for i in out if i in store.records][:40]
            else:
                recs = sorted(store.records.values(), key=lambda r: r.get("added", ""), reverse=True)[:60]
            return self.send(200, [{"id": r["id"], "title": r.get("title"), "year": r.get("year"), "authors": ", ".join((r.get("authors") or [])[:3]),
                                    "summary": (r.get("summary") or "")[:400], "pdf": bool(r.get("library_pdf") and Path(r["library_pdf"]).exists()),
                                    "tags": r.get("tags") or []} for r in recs])
        if u.path == "/api/pdf":
            r = store.records.get(q.get("id", ""))
            p = Path(r["library_pdf"]) if r and r.get("library_pdf") else None
            if not p or not p.exists() or not store.allowed(p):
                return self.send(404, {"error": "no PDF"})
            return self.send(200, p.read_bytes(), "application/pdf")
        if u.path == "/api/kg/outline":
            return self.send(200, kg.outline(q.get("q", "")))
        if u.path == "/api/kg":
            return self.send(200, kg.graph(int(q.get("limit", 300)), q.get("q", "")) | {"stats": kg.stats()})
        if u.path == "/api/tasks":
            return self.send(200, {"tasks": tasks.listing(), "running": worker.running if worker else None})
        if u.path == "/api/goals":
            return self.send(200, {"goals": goals.listing(), "running": goal_runner.current if goal_runner else None,
                                   "overseers": goals.overseer_choices(sys.modules[__name__]), "deleted": goals.deleted_goals(), "projects": list(store.projects) if hasattr(store, "projects") else []})
        if u.path == "/api/goal":
            try:
                return self.send(200, goals.detail(q.get("id", "")))
            except (OSError, ValueError):
                return self.send(404, {"error": "no such goal"})
        if u.path == "/api/task_result":
            pth = Path(q.get("path", ""))
            if pth.resolve().parent != tasks.RESULTS.resolve():
                return self.send(404, {"error": "no"})
            return self.send(200, pth.read_bytes(), "text/plain; charset=utf-8")
        if u.path == "/api/projects":
            return self.send(200, guard.projects())
        if u.path == "/api/library":
            f = guard.LIBRARY / "papers.jsonl"
            n = sum(1 for _ in f.open(encoding="utf-8")) if f.exists() else 0
            return self.send(200, {"path": str(guard.LIBRARY), "default": str(guard.DEFAULT_LIBRARY), "papers": n,
                                   "pdfs": len(list((guard.LIBRARY / "pdfs").glob("*.pdf"))) if (guard.LIBRARY / "pdfs").exists() else 0})
        if u.path == "/api/memory":
            return self.send(200, memory.all_())
        if u.path == "/api/notes":
            return self.send(200, {"text": NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""})
        if u.path == "/api/browser/sites":
            return self.send(200, browser.allowed_sites())
        if u.path == "/api/update/status":  # cached for 6 h, so opening the app checks at most a few times a day
            try:
                return self.send(200, updater.check(max_age_s=6 * 3600))
            except Exception as e:
                return self.send(200, {"ok": False, "error": str(e)})
        if u.path == "/api/profile":
            return self.send(200, {"profile": memory.profile(), "summary": memory.profile_block()})
        if u.path == "/api/skills":
            st = skillmod.stats()
            return self.send(200, [dict({k: v[k] for k in ("name", "description", "source", "body")}, **st.get(v["name"], {"uses": 0}))
                                   for v in skillmod.load().values()])
        if u.path == "/api/harnesses":
            return self.send(200, list(load_harnesses().values()))
        if u.path == "/api/atlas/collections":
            return self.send(200, atlas.collections())
        if u.path == "/api/atlas/collection":
            return self.send(200, json.loads(json.dumps(atlas.collection(q["id"]), default=str)))
        if u.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/status":
            procs = plat.list_processes()  # the old PowerShell listing split JSON on commas and always came back empty
            try:
                models = [{"name": m["name"], "gb": round(m["size"] / 1e9, 1)} for m in get("/api/tags")["models"]]
                loaded = [{"name": m["name"], "gpu": m.get("size_vram", 0) > 0} for m in get("/api/ps")["models"]]
                err = None
            except Exception as e:
                models, loaded, err = [], [], f"Ollama not reachable at {OLLAMA}: {e}"
            return self.send(200, {"models": models, "loaded": loaded, "ollama_error": err, "free_gpu_mb": free_gpu_mb(),
                                   "procs": procs, "browser_open": browser._state["page"] is not None,
                                   "folders": store.folders, "index": STATE["index"], "mcp": hub.status(),
                                   "claude": Path(CLAUDE).exists()})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not self._origin_ok():
            return self.send(403, {"error": "Refused: requests from web pages are not accepted (only this app's window and its browser extension)."})
        if self.path == "/api/chat/inject":
            cid = body.get("chat_id") or ""
            with INBOX_LOCK:
                if cid in INBOX:
                    INBOX[cid].append({"id": body.get("id"), "text": str(body.get("text") or "")[:20000]})
                    return self.send(200, {"ok": True})
            return self.send(200, {"ok": False, "reason": "that chat is not running"})
        if self.path == "/api/warm":
            m = body.get("model") or ""
            if not m or ACTIVE["n"] or body.get("device") == "cpu" or WARM.get(m) == "loading":
                return self.send(200, {"ok": False})
            WARM[m] = "loading"  # at once, so a question sent right away waits for this load instead of starting another
            threading.Thread(target=warm_model, args=(m, body.get("ctx")), daemon=True).start()
            return self.send(200, {"ok": True})
        if self.path == "/api/ext/check":
            return self.send(200, websave.check(body))
        if self.path == "/api/ext/save":
            try:
                r = websave.save(body)
            except Exception as e:
                return self.send(200, {"ok": False, "message": f"{type(e).__name__}: {e}"})
            if r.get("ok"):
                threading.Thread(target=lambda: store.load_library(False), daemon=True).start()  # searchable at once
            return self.send(200, r)
        if self.path == "/api/chat":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()

            gone = {"v": False}

            def emit(ev):
                if gone["v"]:
                    raise ClientGone()
                try:
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
                except OSError:  # the window was closed or reloaded: stop the chat quietly
                    gone["v"] = True
                    raise ClientGone() from None
            ACTIVE["n"] += 1
            try:
                chat(body, emit)
            except ClientGone:
                pass
            except Exception as e:
                try:
                    emit({"type": "error", "text": f"{type(e).__name__}: {e}"})
                except ClientGone:
                    pass
            finally:
                ACTIVE["n"] -= 1
                with INBOX_LOCK:
                    INBOX.pop(body.get("chat_id") or "", None)
                if ACTIVE["restart"] and not ACTIVE["n"]:
                    _restart_now()
            return
        if self.path in ("/api/chat", "/api/harness"):
            pass
        if self.path == "/api/harness":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()

            def emit2(ev):
                try:
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
                except OSError:
                    raise ClientGone() from None
            ACTIVE["n"] += 1
            try:
                run_harness(body, emit2)
            except ClientGone:
                pass
            except Exception as e:
                try:
                    emit2({"type": "error", "text": f"{type(e).__name__}: {e}"})
                except ClientGone:
                    pass
            finally:
                ACTIVE["n"] -= 1
                if ACTIVE["restart"] and not ACTIVE["n"]:
                    _restart_now()
            return
        if self.path.startswith("/api/kg/"):
            act = self.path.rsplit("/", 1)[1]
            if act == "node":
                return self.send(200, {"id": kg.add_node(body["label"], body.get("type") or "concept", body.get("notes", ""))})
            if act == "edge":
                kg.add_edge(body["src"], body["dst"], body["rel"], body.get("evidence", ""))
                return self.send(200, {"ok": True})
            if act == "update_node":
                kg.update_node(body["id"], **{k: body[k] for k in ("label", "type", "notes") if k in body})
                return self.send(200, {"ok": True})
            if act == "delete_node":
                kg.delete_node(body["id"])
                return self.send(200, {"ok": True})
            if act == "delete_edge":
                kg.delete_edge(body["id"])
                return self.send(200, {"ok": True})
            if act == "import_atlas":
                return self.send(200, kg.import_atlas(atlas.graph(body["collection_id"], 200), body["collection_id"]))
        if self.path.startswith("/api/goals/"):
            act = self.path.rsplit("/", 1)[1]
            try:
                if act == "create":
                    g = goals.create(body.get("goal", ""), body.get("project", ""), body.get("model", ""), body.get("critic_model", ""),
                                     body.get("overseer_model", ""), body.get("hours") or 0, int(body.get("round_minutes") or 20), app=sys.modules[__name__])
                    return self.send(200, {"ok": True, "id": g["id"]})
                if act == "approve":
                    g = goals.approve(body["id"], body.get("checks") or [], body.get("protect") or [], body.get("plan"))
                    return self.send(200, {"ok": True, "status": g["status"]})
                if act == "edit":
                    goals.edit_goal(body["id"], body.get("goal"), body.get("checks"), body.get("protect"), body.get("env"), body.get("settings"))
                    return self.send(200, {"ok": True})
                if act in ("stop", "pause", "resume", "replan"):
                    return self.send(200, {"ok": True, "status": goals.control(body["id"], act, body.get("comment", ""))})
                if act == "delete":
                    return self.send(200, {"ok": True, "status": goals.delete_goal(body["id"])})
                if act == "restore":
                    return self.send(200, {"ok": True, "status": goals.restore_goal(body["id"])})
                if act == "say":
                    return self.send(200, {"ok": True, "note": goals.say(body["id"], body["text"], sys.modules[__name__])})
                if act == "change":  # accept or reject the critic's proposed goal change
                    return self.send(200, {"ok": True, "change": goals.decide_change(body["id"], bool(body.get("accept")))})
                if act == "overseer":
                    return self.send(200, {"ok": True, "status": goals.set_overseer(body["id"], body.get("model", ""))})
            except Exception as e:
                return self.send(400, {"error": f"{type(e).__name__}: {e}"})
        if self.path.startswith("/api/tasks/"):
            act = self.path.rsplit("/", 1)[1]
            try:
                if act == "add":
                    return self.send(200, tasks.add(**{k: v for k, v in body.items() if k in (
                        "title", "when", "prompt", "harness", "model", "repeat_minutes", "device", "min_gpu_mb",
                        "gpu_wait_min", "if_no_gpu", "stop_after", "unload_others", "options")}))
                if act == "cancel":
                    tasks.cancel(body["id"])
                    return self.send(200, {"ok": True})
                if act == "stop":
                    tasks.stop(body["id"])
                    return self.send(200, {"ok": True, "note": "the task stops at its next step"})
                if act == "run_now":
                    t = next(t for t in tasks.listing() if t["id"] == body["id"])
                    threading.Thread(target=worker.run, args=(t,), daemon=True).start()
                    return self.send(200, {"ok": True})
            except Exception as e:
                return self.send(400, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/api/shutdown":
            self.send(200, {"ok": True})
            _exit_soon(0.5)
            return
        if self.path == "/api/restart":
            if ACTIVE["n"] and not body.get("force"):
                ACTIVE["restart"] = True
                return self.send(200, {"ok": True, "deferred": f"{ACTIVE['n']} chat(s) running; restarting when they finish"})
            self.send(200, {"ok": True})
            _restart_now()
            return
        if self.path == "/api/restart_old":
            subprocess.Popen([sys.executable, str(HERE / "app.py")], cwd=str(HERE), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                             stdout=open(HERE / "bridge.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, BRIDGE_RESTART="1"))
            _exit_soon(0.5)
            return
        if self.path == "/api/approve":
            if body.get("id") in APPROVALS:
                APPROVALS[body["id"]]["ok"] = bool(body.get("ok"))
                APPROVALS[body["id"]]["event"].set()
            return self.send(200, {"ok": True})
        if self.path == "/api/library":
            err = guard.set_library(body.get("path") or guard.DEFAULT_LIBRARY)
            if err:
                return self.send(400, {"error": err})
            apply_library(guard.LIBRARY)
            return self.send(200, {"path": str(guard.LIBRARY)})
        if self.path == "/api/projects":
            ps = guard.projects()
            if body.get("remove"):
                ps.pop(body["remove"], None)
            else:
                folder = (body.get("folder") or "").strip().strip('"')
                if not folder or not Path(folder).is_dir():
                    return self.send(400, {"error": f"not a folder: {folder or '(empty)'}"})
                b = guard.blocked(folder)
                if b:
                    return self.send(400, {"error": b})
                name = (body.get("name") or "").strip() or Path(folder).resolve().name
                ps[name] = {"folder": str(Path(folder).resolve()), "notes": body.get("notes", "")}
            guard.save_projects(ps)
            return self.send(200, ps)
        if self.path == "/api/memory":
            if body.get("delete"):
                memory.delete(body["delete"])
            elif body.get("edit"):
                memory.edit(body["edit"], body["text"])
            elif body.get("text"):
                memory.add(body["text"], body.get("type") or "preference", "user")
            return self.send(200, {"ok": True})
        if self.path == "/api/feedback":
            line = json.dumps(dict(body, at=time.strftime("%Y-%m-%d %H:%M")), ensure_ascii=False)
            with open(HERE / "data" / "feedback.jsonl", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if body.get("rating") == "down" and body.get("comment"):
                memory.add(f"Correction (on: {body.get('question', '')[:80]}): {body['comment']}", "correction", "feedback")
            if body.get("rating") == "up" and body.get("comment"):
                memory.add(body["comment"], "preference", "feedback")
            return self.send(200, {"ok": True})
        if self.path == "/api/extract":
            import base64, tempfile
            raw = base64.b64decode(body["b64"])
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
                fh.write(raw)
            txt = rag.pdf_text(fh.name, 80)
            os.unlink(fh.name)
            return self.send(200, {"text": txt})
        if self.path == "/api/notes":
            NOTES.write_text(body.get("text", ""), encoding="utf-8")
            return self.send(200, {"ok": True})
        if self.path == "/api/browser/open":
            return self.send(200, {"text": browser.call(browser.open_url, body.get("url") or "https://www.google.com")[:300]})
        if self.path == "/api/browser/close":
            browser.call(browser.close)
            return self.send(200, {"ok": True})
        if self.path == "/api/browser/sites":
            browser.SITES.write_text(json.dumps({"allow_all": bool(body.get("allow_all")), "sites": body.get("sites", [])}, indent=1), encoding="utf-8")
            return self.send(200, {"ok": True})
        if self.path == "/api/pick_folder":
            return self.send(200, {"path": pick_folder()})
        if self.path == "/api/folder":
            if body.get("remove"):
                store.remove_folder(body["remove"])
            elif body.get("add"):
                if not Path(body["add"]).is_dir():
                    return self.send(400, {"error": "not a folder"})
                try:
                    store.add_folder(body["add"])
                except PermissionError as e:
                    return self.send(400, {"error": str(e)})
            threading.Thread(target=build_index, daemon=True).start()
            return self.send(200, {"ok": True})
        if self.path == "/api/reindex":
            threading.Thread(target=build_index, kwargs={"with_pdfs": bool(body.get("pdfs"))}, daemon=True).start()
            return self.send(200, {"ok": True})
        if self.path == "/api/mcp/reload":
            hub.errors.clear()
            threading.Thread(target=hub.start, daemon=True).start()
            return self.send(200, {"ok": True})
        if self.path.startswith("/api/atlas/"):
            act = self.path.rsplit("/", 1)[1]
            try:
                if act == "search":
                    r = atlas.search(body["query"], body.get("limit") or 15, body.get("from_year"), body.get("scope") or "cs_methods")
                elif act == "download":
                    r = atlas.download(body["paper_ids"])
                elif act == "graph":
                    r = atlas.graph(body["collection_id"])
                elif act == "ask":
                    r = atlas.ask(body["collection_id"], body["question"], body.get("model") or DEFAULT_MODEL)
                else:
                    return self.send(404, {"error": "unknown"})
                return self.send(200, json.loads(json.dumps(r, default=str)))
            except Exception as e:
                return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        if self.path == "/api/profile/forget":
            memory.forget_profile()
            return self.send(200, {"ok": True})
        if self.path == "/api/study/digest":  # whole-paper / web-page digest, streamed as progress lines then the digest
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()

            def emit(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()
            try:
                ref = str(body.get("ref") or "").strip()
                if ref.lower().endswith(".pdf") and not study.is_url(ref):
                    ok, why = guard.can_read(ref, store.folders)
                    if not ok:
                        raise PermissionError(why)
                model = resolve_model(body.get("model") or DEFAULT_MODEL, emit)
                d = study.digest(sys.modules[__name__], ref, model, emit, resolve_pdf, body.get("lang") if body.get("lang") not in (None, "auto", "en") else "")
                emit({"type": "digest", "digest": d, "markdown": study.bullets_md(d)})
            except Exception as e:
                emit({"type": "error", "text": f"{type(e).__name__}: {e}"})
            return
        if self.path == "/api/improvements":
            r = improve_change(body)
            return self.send(400 if r.get("error") else 200, r)
        if self.path == "/api/ollama/pull":  # runs in the background; the Models tab shows /api/ollama/downloads
            m = (body.get("model") or "").strip()
            if not m:
                return self.send(400, {"error": "no model name"})
            start_pull(m)
            return self.send(200, {"ok": True, "model": m})
        if self.path == "/api/update/check":
            return self.send(200, updater.check())
        if self.path == "/api/update/apply":
            r = updater.apply()
            if r.get("applied"):
                threading.Timer(1.0, _restart_now).start()
            return self.send(200, r)
        if self.path == "/api/unload":
            for m in get("/api/ps")["models"]:
                urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", json.dumps(
                    {"model": m["name"], "keep_alive": 0}).encode(), {"Content-Type": "application/json"}), timeout=60).read()
            return self.send(200, {"ok": True})
        self.send(404, {"error": "not found"})


MD_EXT = (".md", ".markdown")
MD_SKIP = {"node_modules", "__pycache__", "site-packages", "venv", "dist", "build", "backups", "browser_profile", "wandb", "mlruns"}


def md_files(folder, limit=500):
    """Markdown files in a project folder (skips hidden folders, environments, caches and anything the guard blocks):
    top-level files first, then the most recently changed."""
    root, out = Path(folder), []
    for dp, dns, fns in os.walk(root):
        depth = len(Path(dp).relative_to(root).parts)
        dns[:] = [] if depth >= 6 else [d for d in dns if not d.startswith(".") and d not in MD_SKIP and not guard.blocked(os.path.join(dp, d))]
        for f in fns:
            if f.lower().endswith(MD_EXT) and len(out) < limit:
                p = Path(dp) / f
                try:
                    st = p.stat()
                except OSError:
                    continue
                out.append({"rel": p.relative_to(root).as_posix(), "size": st.st_size, "mtime": st.st_mtime})
    out.sort(key=lambda r: ("/" in r["rel"], -r["mtime"]))
    return out


worker = None
goal_runner = None
MCP_PORT = int(os.environ.get("BRIDGE_MCP_PORT", "8792"))


def start_mcp():
    """Keep the app's MCP server running at http://127.0.0.1:8792/mcp whenever the app runs, so any MCP client
    (Claude Code, Cursor, LM Studio, other agents) can use the library tools. Started once, checked every minute."""
    import socket
    if os.environ.get("BRIDGE_NO_MCP") == "1":
        return
    proc = None
    while True:
        with socket.socket() as so:
            busy = so.connect_ex(("127.0.0.1", MCP_PORT)) == 0
        if not busy and (proc is None or proc.poll() is not None):
            log = open(HERE / "data" / "mcp_server.log", "a", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(HERE / "mcp_server.py"), "--http", str(MCP_PORT)], cwd=str(HERE), stdout=log,
                                    stderr=subprocess.STDOUT, env=dict(os.environ, BRIDGE_NO_GOALS="1"),
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            print(f"MCP server started on http://127.0.0.1:{MCP_PORT}/mcp (pid {proc.pid})", flush=True)
        time.sleep(60)


def main():
    global worker, goal_runner
    worker = tasks.Worker(sys.modules[__name__])
    srv = None
    for _ in range(40):  # after a self-restart the old process may still hold the port for a moment
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
            break
        except OSError:
            time.sleep(0.5)
    if srv is None:  # another copy serves the port: exit before starting anything (a portless copy once ran goals unseen)
        print(f"port {PORT} is taken by another copy of the app; exiting", flush=True)
        os._exit(1)
    if os.environ.get("BRIDGE_NO_GOALS") != "1":
        goal_runner = goals.Runner(sys.modules[__name__])
    threading.Thread(target=start_mcp, daemon=True).start()
    threading.Thread(target=build_index, daemon=True).start()
    threading.Thread(target=hub.start, daemon=True).start()
    print(f"Local Research Bridge on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
