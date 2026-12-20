"""Check for and install updates of this app from its git remote, without the user running git.

check():  fetch, then say how many commits are new upstream and what they are.
apply():  fast-forward only (never merges or discards your work), reinstall packages if requirements.txt
          changed, and report; the caller restarts the app.
The app's own self-edits are committed locally, so a branch that has both local and upstream commits is
'diverged': apply() refuses and explains, rather than rewriting anything."""
import subprocess
import sys
import time
from pathlib import Path

import platform_util as plat

HERE = Path(__file__).resolve().parent
_last = {"t": 0, "result": None}


def _git(*args, timeout=60):
    r = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=timeout, **({"creationflags": plat.CREATE_NO_WINDOW} if plat.IS_WIN else {}))
    return r.returncode, (r.stdout + r.stderr).strip()


def _upstream():
    code, up = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if code == 0:
        return up
    code, out = _git("remote")
    if code or not out:
        return ""
    remote = out.splitlines()[0]
    for b in ("main", "master"):
        if _git("rev-parse", "--verify", "--quiet", f"refs/remotes/{remote}/{b}")[0] == 0:
            return f"{remote}/{b}"
    return f"{remote}/main"


def check(max_age_s=0):
    """{'ok', 'branch', 'upstream', 'behind', 'ahead', 'commits': [..], 'dirty', 'error'}"""
    if max_age_s and _last["result"] and time.time() - _last["t"] < max_age_s:
        return _last["result"]
    if not (HERE / ".git").exists():
        return {"ok": False, "error": "This copy is not a git checkout, so it cannot update itself."}
    code, out = _git("fetch", "--quiet", "--prune", timeout=120)
    if code:
        return {"ok": False, "error": "Could not reach the update server: " + out[-300:]}
    up = _upstream()
    _, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if not up or _git("rev-parse", "--verify", "--quiet", up)[0]:
        return {"ok": False, "branch": branch, "error": "No upstream branch to update from."}
    _, counts = _git("rev-list", "--left-right", "--count", f"HEAD...{up}")
    ahead, behind = (int(x) for x in counts.split())
    _, log = _git("log", "--format=%h %ad %s", "--date=short", f"HEAD..{up}", "-n", "30")
    _, dirty = _git("status", "--porcelain", "--untracked-files=no")
    res = {"ok": True, "branch": branch, "upstream": up, "behind": behind, "ahead": ahead,
           "commits": [l for l in log.splitlines() if l.strip()], "dirty": bool(dirty.strip())}
    _last.update(t=time.time(), result=res)
    return res


def apply():
    st = check()
    if not st.get("ok"):
        return st
    if not st["behind"]:
        return dict(st, applied=False, message="Already up to date.")
    if st["dirty"]:
        return dict(st, applied=False, message="You have uncommitted changes to the app's files. Commit or undo them first "
                                               "(the app's own self-edits are committed automatically).")
    if st["ahead"]:
        return dict(st, applied=False, message=f"This copy has {st['ahead']} local commits that are not upstream, and upstream has "
                                               f"{st['behind']} new ones. Merge them by hand (git pull) so nothing is lost.")
    _, before = _git("rev-parse", "HEAD")
    code, out = _git("merge", "--ff-only", st["upstream"], timeout=120)
    if code:
        return dict(st, applied=False, message="Update failed: " + out[-400:])
    _, changed = _git("diff", "--name-only", before, "HEAD")
    msg = f"Updated {st['behind']} commits."
    if "requirements.txt" in changed.split():
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(HERE / "requirements.txt")],
                           capture_output=True, text=True, timeout=1800, **({"creationflags": plat.CREATE_NO_WINDOW} if plat.IS_WIN else {}))
        msg += " Packages " + ("updated." if r.returncode == 0 else "failed to update: " + (r.stdout + r.stderr)[-300:])
    _last["result"] = None
    return dict(st, applied=True, behind=0, message=msg + " Restarting…")
