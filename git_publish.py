"""Publish app updates to GitHub without ever publishing private text.

Two steps, both driven from Settings: preview() lists exactly what would be
committed and what was excluded and why; publish() re-checks, stages only that
allowlist (never `git add -A`), commits, and pushes the current branch to
origin (never force). Conversations, papers, chats, memory, goals, backups,
logs and secrets are hard-excluded: data/ and index/ are never staged, and if
a tracked file matches a private pattern the publish stops and reports it
instead of pushing.
"""
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

PRIVATE_DIRS = {"data", "index", ".venv", "venv", "__pycache__", "browser_profile",
                "node_modules", "conversations", "chats", "papers", "paper_library", "backups"}
PRIVATE_NAME = re.compile(
    r"(^\.env($|\.)|secret|credential|private_filters?|^mcp_servers\.json$|"
    r"\.bak(-|$)|\.log$|\.pdf$|\.pem$|\.key$|\.p12$|^id_rsa|\.zip$|\.sqlite3?$|^folders\.json$|"
    r"conversation|chat[_-]?export)", re.I)
# New (untracked) files are staged only from app source locations/extensions.
ALLOW_DIRS = {"tests", "docs", "skills", "harnesses", "edge_extension", "paper_atlas", ".github", "assets"}
ALLOW_EXT = {".py", ".md", ".html", ".js", ".css", ".json", ".txt", ".toml",
             ".yml", ".yaml", ".png", ".ico", ".webp", ".sh", ".cmd", ".bat", ".ps1", ".vbs", ".command"}
ROOT_OK = {".gitignore", ".gitattributes", "requirements.txt", "LICENSE", "NOTICE", "COPYING"}  # i054: full AGPL text must publish


def _norm(path):
    return str(path).replace("\\", "/").strip().strip('"')


def private_reason(path):
    """Why this path must never be published, or '' if it is app source."""
    p = _norm(path)
    if not p or p.startswith("/") or ".." in p.split("/"):
        return "outside the app folder"
    parts = p.split("/")
    for part in parts[:-1]:
        if part.lower() in PRIVATE_DIRS:
            return f"private folder ({part}/: conversations, papers, memory and app data stay on this computer)"
    if PRIVATE_NAME.search(parts[-1]):
        return "private file type (backup, log, paper PDF, secret/credential or local config)"
    return ""


def allowlisted(path):
    """May a new untracked file be staged? Tracked files use private_reason only."""
    p = _norm(path)
    if private_reason(p):
        return False
    parts = p.split("/")
    ext = os.path.splitext(parts[-1])[1].lower()
    if len(parts) == 1:
        return p in ROOT_OK or ext in ALLOW_EXT
    return parts[0] in ALLOW_DIRS and ext in ALLOW_EXT


def classify(entries):
    """entries: [(status_xy, path)] from git status. Returns (include, excluded, blocked)."""
    include, excluded, blocked = [], [], []
    for xy, path in entries:
        p = _norm(path)
        why = private_reason(p)
        if xy in ("??", "!!"):
            if why:
                excluded.append({"path": p, "reason": why})
            elif allowlisted(p):
                include.append(p)
            else:
                excluded.append({"path": p, "reason": "not in the app-source allowlist"})
        elif why:
            blocked.append({"path": p, "reason": f"tracked file matches a private pattern: {why}"})
        else:
            include.append(p)
    return include, excluded, blocked


def _git(args, timeout=30, runner=None):
    runner = runner or subprocess.run
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = runner(["git", "-C", str(HERE)] + list(args), capture_output=True, text=True,
               timeout=timeout, creationflags=CREATE_NO_WINDOW, env=env)
    # stdout is NOT stripped: git status --porcelain starts entries with a space
    return r.returncode, (r.stdout or "").rstrip("\r\n"), (r.stderr or "").strip()


def _state(runner=None):
    code, out, err = _git(["rev-parse", "--is-inside-work-tree"], runner=runner)
    if code or out != "true":
        return {"ok": False, "error": "not a git repository: " + (err or out or "git not found")}
    git_dir = HERE / ".git"
    for marker, label in (("MERGE_HEAD", "merge"), ("REBASE_HEAD", "rebase"),
                          ("rebase-merge", "rebase"), ("rebase-apply", "rebase"),
                          ("CHERRY_PICK_HEAD", "cherry-pick")):
        if (git_dir / marker).exists():
            return {"ok": False, "error": f"a {label} is in progress; finish or abort it first"}
    code, branch, err = _git(["symbolic-ref", "--short", "-q", "HEAD"], runner=runner)
    if code or not branch:
        return {"ok": False, "error": "detached HEAD; check out a branch first"}
    code, upstream, _ = _git(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"], runner=runner)
    ahead = behind = 0
    if not code and upstream:
        _, counts, _ = _git(["rev-list", "--left-right", "--count", "HEAD...@{upstream}"], runner=runner)
        parts = counts.split()
        ahead = int(parts[0]) if parts else 0
        behind = int(parts[1]) if len(parts) > 1 else 0
    return {"ok": True, "branch": branch, "upstream": upstream if not code else "",
            "ahead": ahead, "behind": behind}


def preview(runner=None):
    st = _state(runner)
    if not st["ok"]:
        return st
    code, out, err = _git(["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"], runner=runner)
    if code:
        return {"ok": False, "error": "git status failed: " + (err or out)}
    entries, fields = [], out.split("\0") if out else []
    i = 0
    while i < len(fields):
        f = fields[i]; i += 1
        if len(f) < 4:
            continue
        xy, path = f[:2], f[3:]
        if "R" in xy or "C" in xy:  # rename/copy: next field is the original path
            i += 1
        entries.append((xy, path))
    include, excluded, blocked = classify(entries)
    # Audit every tracked file, not just changed ones.
    _, tracked, _ = _git(["ls-files"], runner=runner)
    audit = [{"path": p, "reason": private_reason(p)} for p in tracked.splitlines()
             if p and private_reason(p)]
    return {"ok": True, "branch": st["branch"], "upstream": st["upstream"], "ahead": st["ahead"],
            "branch_advice": branch_advice(st["branch"]),
            "behind": st.get("behind", 0),
            "include": include, "excluded": excluded, "blocked": blocked,
            "tracked_private": audit,
            "note": "data/ (chats, memory, knowledge graph, goals, private filters), index/, "
                    "papers/PDFs, backups, logs and secrets are never staged."}


def run_tests(runner=None, timeout=900):
    """i052: run all tests before push; return (ok, tail)."""
    import glob, sys
    files = sorted(glob.glob(str(HERE / "tests" / "test_*.py")))
    if (HERE / "_selftest.py").exists():
        files.append(str(HERE / "_selftest.py"))
    # i049: the pre-push test run must never touch the real wake task/timers.
    env = dict(os.environ, BRIDGE_NO_WAKE="1")
    for f in files:
        r = (runner or subprocess.run)([sys.executable, f], capture_output=True, text=True,
                                       timeout=timeout, cwd=str(HERE), creationflags=CREATE_NO_WINDOW, env=env)
        if r.returncode:
            return False, f"{Path(f).name} failed:\n{((r.stdout or '') + (r.stderr or ''))[-3000:]}"
    return True, f"{len(files)} test files passed"

def publish(message="", runner=None, test_runner=None, skip_tests=False):
    message = (message or "").strip() or "App update"
    if len(message) > 200:
        return {"ok": False, "error": "commit message too long (200 characters max)"}
    pv = preview(runner)
    if not pv["ok"]:
        return pv
    if pv.get("behind"):
        return {"ok": False, "error": f"local branch is {pv['behind']} commit(s) behind "
                f"{pv['upstream']}; pull/rebase first (push would be rejected "
                "non-fast-forward). Nothing was staged or committed.", "preview": pv}
    if not skip_tests and pv["include"]:
        ok, tail = run_tests(runner=test_runner)
        if not ok:
            return {"ok": False, "error": "tests failed, nothing staged or pushed: " + tail, "preview": pv}
    if pv["blocked"]:
        return {"ok": False, "error": "stopped: tracked private file(s) would be published: "
                + ", ".join(b["path"] for b in pv["blocked"]), "preview": pv}
    if not pv["include"] and not pv["ahead"]:
        return {"ok": True, "nothing": True,
                "message": "Nothing to commit and no local commits to push."}
    if pv["include"]:
        for j in range(0, len(pv["include"]), 100):
            code, out, err = _git(["add", "--"] + pv["include"][j:j + 100], runner=runner)
            if code:
                return {"ok": False, "error": "git add failed: " + (err or out)}
        code, staged, err = _git(["diff", "--cached", "--name-only"], runner=runner)
        staged = [s for s in staged.splitlines() if s]
        bad = [s for s in staged if private_reason(s) or s not in pv["include"]]
        if bad:
            return {"ok": False, "error": "stopped before committing: staged file(s) outside the "
                    "preview allowlist: " + ", ".join(bad)}
        if staged:
            code, out, err = _git(["commit", "-m", message], timeout=60, runner=runner)
            if code:
                return {"ok": False, "error": "git commit failed: " + (err or out)}
    code, head, _ = _git(["rev-parse", "--short", "HEAD"], runner=runner)
    args = ["push", "origin", pv["branch"]] if pv["upstream"] else ["push", "-u", "origin", pv["branch"]]
    code, out, err = _git(args, timeout=180, runner=runner)
    if code:
        return {"ok": False, "commit": head,
                "error": "committed locally but push failed: " + (err or out)}
    return {"ok": True, "commit": head, "branch": pv["branch"],
            "files": pv["include"], "message": f"Pushed {head} to origin/{pv['branch']} "
            f"({len(pv['include'])} file(s) committed)."}


# ---- i057: each AI session works on its own branch -------------------------
def session_branch_name(slug, today=None):
    """ai/YYYYMMDD-<slug>: one branch per AI session, so sessions never fight
    over main and Peter reviews/merges each wave separately."""
    import datetime
    clean = re.sub(r"[^a-z0-9]+", "-", str(slug or "session").lower()).strip("-")[:40] or "session"
    day = (today or datetime.date.today()).strftime("%Y%m%d")
    return f"ai/{day}-{clean}"


def branch_advice(branch):
    if branch in ("main", "master"):
        return ("You are on " + branch + ". AI sessions should work on their own branch "
                "(Settings -> Start AI session branch, or git checkout -b ai/YYYYMMDD-<task>) "
                "and be merged after review; see docs/AI_SESSIONS.md.")
    if branch.startswith("ai/"):
        return "AI session branch: publish pushes this branch only; merge to main after review."
    return ""


def start_session_branch(slug, runner=None, today=None):
    """Create (or check out) this session's branch. Refuses with tracked changes
    in flight, so a session never inherits another session's half-done work."""
    st = _state(runner)
    if not st["ok"]:
        return st
    name = session_branch_name(slug, today)
    if st["branch"] == name:
        return {"ok": True, "branch": name, "message": f"Already on {name}."}
    code, out, err = _git(["status", "--porcelain", "--untracked-files=no"], runner=runner)
    if code:
        return {"ok": False, "error": "git status failed: " + (err or out)}
    if out.strip():
        return {"ok": False, "error": "tracked files have uncommitted changes; commit or stash them "
                "before starting a session branch, so sessions do not mix work.", "branch": st["branch"]}
    code, _, _ = _git(["rev-parse", "--verify", "-q", "refs/heads/" + name], runner=runner)
    args = ["checkout", name] if code == 0 else ["checkout", "-b", name]
    code, out, err = _git(args, runner=runner)
    if code:
        return {"ok": False, "error": "git checkout failed: " + (err or out)}
    return {"ok": True, "branch": name,
            "message": f"On {name}. Work here; Preview push publishes this branch, merge to main after review."}
