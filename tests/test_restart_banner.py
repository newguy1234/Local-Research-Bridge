"""i110 restart-banner: content-hash baseline, live index.html, JS wiring.

Standalone (no app import -- importing app.py has side effects): the pure
helpers are lifted out of app.py by AST and exercised against a temp dir.
"""
import ast
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
app = (ROOT / "app.py").read_text(encoding="utf-8")
html = (ROOT / "index.html").read_text(encoding="utf-8")

fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, extra if not cond else "")
    if not cond:
        fails.append(name)


# --- lift the pure helpers + file lists out of app.py -----------------------
tree = ast.parse(app)
lists = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 \
            and isinstance(node.targets[0], ast.Name) \
            and node.targets[0].id in ("_CODE_FILES", "_LIVE_FILES"):
        lists[node.targets[0].id] = ast.literal_eval(node.value)
check("file lists present", set(lists) == {"_CODE_FILES", "_LIVE_FILES"}, str(lists))
check("index.html not restart code", "index.html" not in lists.get("_CODE_FILES", ()))
check("index.html is live-served file", lists.get("_LIVE_FILES") == ("index.html",))
for f in ("app.py", "goals.py", "knowledge_growth.py", "peer_network.py"):
    check(f"{f} tracked for restart", f in lists.get("_CODE_FILES", ()))
check("index.html served live from disk",
      '(HERE / "index.html").read_bytes()' in app)
check("mtime baseline gone", "_CODE_MTIME" not in app and "st_mtime >" not in app)
check("sha256 baseline at boot", "_CODE_HASH = _code_baseline(" in app
      and "hashlib.sha256" in app)

ns = {"hashlib": hashlib, "Path": Path}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in (
            "_file_sha256", "_code_baseline", "_changed_files", "restart_needed"):
        exec(compile(ast.Module([node], []), "app.py", "exec"), ns)
check("helpers lifted", all(k in ns for k in
      ("_file_sha256", "_code_baseline", "_changed_files", "restart_needed")))

# --- hash semantics ----------------------------------------------------------
tmp = Path(tempfile.mkdtemp())
(tmp / "app.py").write_text("x = 1\n")
(tmp / "goals.py").write_text("y = 2\n")
(tmp / "index.html").write_text("<html>v1</html>\n")
code = ns["_code_baseline"](tmp, ("app.py", "goals.py", "missing.py"))
live = ns["_code_baseline"](tmp, ("index.html",))
check("clean baseline no changes", ns["_changed_files"](tmp, code) == [])

future = time.time() + 3600
os.utime(tmp / "app.py", (future, future))  # touch only, same bytes
check("touch (mtime only) is not a change", ns["_changed_files"](tmp, code) == [])

st = (tmp / "goals.py").stat()
(tmp / "goals.py").write_text("y = 3\n")  # same size...
os.utime(tmp / "goals.py", (st.st_atime, st.st_mtime))  # ...and same mtime
check("content change with preserved mtime+size detected",
      ns["_changed_files"](tmp, code) == ["goals.py"])

(tmp / "missing.py").write_text("z = 4\n")
check("file appearing after boot detected",
      "missing.py" in ns["_changed_files"](tmp, code))
(tmp / "app.py").unlink()
check("deleted file detected", "app.py" in ns["_changed_files"](tmp, code))

# --- restart_needed() shape: index.html => reload, never restart ------------
tmp2 = Path(tempfile.mkdtemp())
(tmp2 / "app.py").write_text("x = 1\n")
(tmp2 / "index.html").write_text("<html>v1</html>\n")
ns.update(HERE=tmp2,
          _CODE_HASH=ns["_code_baseline"](tmp2, ("app.py",)),
          _LIVE_HASH=ns["_code_baseline"](tmp2, ("index.html",)))
r = ns["restart_needed"]()
check("clean: nothing needed", r["needed"] is False and r["reload_needed"] is False, str(r))
(tmp2 / "index.html").write_text("<html>v2</html>\n")
r = ns["restart_needed"]()
check("index.html change: reload only, no restart",
      r["needed"] is False and r["reload_needed"] is True
      and r["reload_files"] == ["index.html"] and r["files"] == [], str(r))
(tmp2 / "app.py").write_text("x = 2\n")
r = ns["restart_needed"]()
check("code change: restart needed with message",
      r["needed"] is True and r["files"] == ["app.py"] and "app.py" in r["message"], str(r))

# --- restart endpoint carries boot_time --------------------------------------
check("restart endpoint returns boot_time (immediate + deferred)",
      app.count('"boot_time": BOOT_TIME') >= 4)  # health, status, restart x2

# --- JS wiring ---------------------------------------------------------------
check("banner button calls restartNow()", 'onclick="restartNow()"' in html)
check("banner no longer fire-and-forget posts restart",
      "post(\\'/api/restart\\').then(r=>{if(r.deferred)alert(r.deferred);})" not in html)
check("restartNow waits/reloads", "async function restartNow()" in html
      and "waitRestart();" in html and "catch (e) { waitRestart(); }" in html)
check("deferred restart waits long, no blind reload",
      html.count("waitRestart(30 * 60 * 1000, false)") >= 2)  # banner + /restart
check("waitRestart takes timeout + reloadOnTimeout",
      "async function waitRestart(timeoutMs = 20000, reloadOnTimeout = true)" in html
      and "if (reloadOnTimeout) location.reload();" in html)
check("waitRestart single loop, deadline extendable",
      "window._waitingRestart" in html and "window._restartWaitUntil" in html)
check("status() reloads once on boot_time change",
      "s.boot_time !== window._boot" in html and "window._bootReloaded = true" in html)
check("reload-only banner offers page reload",
      "rn.reload_needed" in html and "Reload page" in html
      and "rn.needed || rn.reload_needed" in html)
check("/restart command deferred also waits",
      "if (r.deferred) { say(r.deferred, 'meta'); waitRestart(30 * 60 * 1000, false); }" in html)

total = 29
print(f"\n{total - len(fails)}/{total} passed" if not fails else f"\nFAILURES: {fails}")
sys.exit(1 if fails else 0)
