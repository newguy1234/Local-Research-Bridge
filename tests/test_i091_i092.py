"""i091 damaged timers file is never replaced; i092 backup/restore for real.

Everything in temp folders: BRIDGE_TASKS_FILE / BRIDGE_TASK_RESULTS point at a
temp dir and BRIDGE_NO_WAKE=1, so the real timers, wake task and data/ are
never touched. Run: python tests/test_i091_i092.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
TMP = Path(tempfile.mkdtemp(prefix="i091-i092-"))
os.environ["BRIDGE_TASKS_FILE"] = str(TMP / "tasks.json")
os.environ["BRIDGE_TASK_RESULTS"] = str(TMP / "task_results")
os.environ["BRIDGE_NO_WAKE"] = "1"

import backup as backupmod  # noqa: E402
import tasks  # noqa: E402

fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {extra}"))
    if not cond:
        fails.append(name)


# ---------------- i091: a damaged timers file loses nothing ----------------
good = [{"id": "aaa11111", "title": "keep me", "due": "2026-12-23T04:30:00",
         "prompt": "grow", "status": "waiting", "runs": [], "repeat_minutes": 1440,
         "model": "muse-glimmer-1.5", "options": {}, "harness": ""},
        {"id": "bbb22222", "title": "and me", "due": "2026-12-23T05:00:00",
         "prompt": "check", "status": "waiting", "runs": [], "repeat_minutes": 0,
         "model": "muse-glimmer-1.5", "options": {}, "harness": ""}]
damaged = (json.dumps(good, indent=1)[:-40]).encode()  # truncated mid-record
tasks.FILE.write_bytes(damaged)

check("i091 listing warns instead of pretending no timers",
      tasks.listing() == [] and tasks.warning() and tasks.warning()["recoverable"])
preserved = list(TMP.glob("tasks.json.corrupt-*"))
check("i091 damaged bytes preserved byte-for-byte",
      len(preserved) == 1 and preserved[0].read_bytes() == damaged, str(preserved))
check("i091 warning names the preserved copy",
      preserved and preserved[0].name in tasks.warning()["error"])

for label, fn in (("add", lambda: tasks.add("new", "in 1h", "p")),
                  ("cancel", lambda: tasks.cancel("aaa11111")),
                  ("direct _save", lambda: tasks._save([])),
                  ("worker _update", lambda: tasks.Worker.__new__(tasks.Worker)._update("aaa11111", status="done"))):
    try:
        fn()
        refused = label == "worker _update"  # _update logs instead of raising, by design
    except tasks.TimersDamaged:
        refused = True
    check(f"i091 {label} cannot replace the damaged file",
          refused and tasks.FILE.read_bytes() == damaged)

check("i091 set_timer tool reports the damage, schedules nothing",
      "error" in tasks.run_tool("set_timer", {"title": "x", "when": "in 1h", "prompt": "p"})
      and tasks.FILE.read_bytes() == damaged)
check("i091 set_wake leaves the wake task alone while damaged",
      tasks.set_wake() is None and tasks.FILE.read_bytes() == damaged)
w = tasks.Worker.__new__(tasks.Worker)
w.app, w.running = None, None
w.tick()  # must pause quietly: no run, no save, no crash
check("i091 worker tick pauses on a damaged file", tasks.FILE.read_bytes() == damaged)

r = tasks.recover("salvage")
saved = json.loads(tasks.FILE.read_text())
check("i091 salvage recovers every complete timer",
      r["ok"] and r["recovered"] == 1 and [t["id"] for t in saved] == ["aaa11111"], str(r))
check("i091 warning clears after recovery", tasks.warning() is None and len(tasks.listing()) == 1)
check("i091 damaged original still preserved after recovery",
      preserved[0].read_bytes() == damaged)
check("i091 recovery is logged", "recovered 1 timer" in (TMP / "timers-recovery.log").read_text())
t = tasks.add("after recovery", "in 2h", "p")
check("i091 adding works again after recovery", len(tasks.listing()) == 2 and t["id"])

# explicit empty recovery, and a non-list file counts as damaged too
tasks.FILE.write_text('{"not": "a list"}')
check("i091 non-list timers file is damaged, not emptied",
      tasks.listing() == [] and tasks.warning() is not None)
r = tasks.recover("empty")
check("i091 explicit empty recovery starts clean, copy kept",
      r["ok"] and r["recovered"] == 0 and json.loads(tasks.FILE.read_text()) == []
      and len(list(TMP.glob("tasks.json.corrupt-*"))) >= 2)
check("i091 recover on a healthy file is a no-op", tasks.recover("salvage")["ok"])

# atomic save leaves no tmp litter
check("i091 atomic save leaves no tmp files", not list(TMP.glob("*.tmp-*")))

# ---------------- i092: backup -> empty folder -> compare every file ----------------
src = TMP / "src"
(src / "data" / "goals" / "g1").mkdir(parents=True)
(src / "data" / "task_results").mkdir(parents=True)
files = {
    "data/profile.json": b'{"name": "demo", "notes": ["memory"]}',
    "data/lessons.jsonl": b'{"text": "remember this"}\n{"text": "and this"}\n',
    "data/settings.json": b'{"model": "muse-glimmer-1.5", "level": "deep"}',
    "data/tasks.json": json.dumps(good).encode(),
    "data/improvements.json": b'[{"id": "i091", "status": "done"}]',
    "data/goals/g1/goal.json": b'{"goal": "demo", "round": 43}',
    "data/goals/g1/journal.md": "# journal\nround 43\n".encode(),
    "data/task_results/r1.md": b"# result\nok\n",
    "data/kg.sqlite3": bytes(range(256)) * 40,  # binary survives byte-for-byte
    "folders.json": b'["C:/papers"]',
}
for arc, blob in files.items():
    (src / arc).write_bytes(blob)
(src / "data" / "goals" / "empty-goal").mkdir(parents=True)
(src / "data" / ".env").write_text("KEY=nope")
(src / "data" / "mcp_servers.json").write_text('{"secret": "nope"}')
(src / "data" / "bridge.log").write_text("log")
ui = {"history": [{"role": "user", "content": "hello chat"}],
      "settings": {"model": "muse-glimmer-1.5", "level": "deep"}}

r = backupmod.create_backup(root=src, ui_state=ui)
check("i092 backup created", r["ok"] and Path(r["path"]).exists(), str(r))
check("i092 no tmp zip left behind", not list((src / "data" / "backups").glob("*.tmp-*")))
v = backupmod.verify_backup(r["name"], root=src)
check("i092 verify_backup proves checksums", v["ok"] and v["files"] == len(files) + 1, str(v))

dst = TMP / "empty-restore"
(dst / "data" / "backups").mkdir(parents=True)
shutil.copy(src / "data" / "backups" / r["name"], dst / "data" / "backups" / r["name"])
rr = backupmod.restore_backup(r["name"], root=dst)
check("i092 restore into an empty folder", rr["ok"] and rr["restored"] == len(files), str(rr))
mismatch = [arc for arc, blob in files.items()
            if not (dst / arc).exists()
            or hashlib.sha256((dst / arc).read_bytes()).hexdigest() != hashlib.sha256(blob).hexdigest()]
check("i092 every restored file matches the original (sha256)", not mismatch, str(mismatch))
check("i092 chats + settings round-trip via ui_state",
      rr["ui_state"]["history"][0]["content"] == "hello chat"
      and rr["ui_state"]["settings"]["level"] == "deep")
check("i092 secrets/logs were never in the backup",
      not (dst / "data" / ".env").exists() and not (dst / "data" / "mcp_servers.json").exists()
      and not (dst / "data" / "bridge.log").exists())
check("i092 pre-restore backup saved even into an empty folder",
      (dst / "data" / "backups" / rr["pre_restore_backup"]).exists())
check("i092 empty folders survive restore", (dst / "data" / "goals" / "empty-goal").is_dir())
check("i092 restored timers load as timers",
      [t["id"] for t in json.loads((dst / "data" / "tasks.json").read_text())] == ["aaa11111", "bbb22222"])

# tampered backup: checksum mismatch -> nothing at all is written
tampered = dst / "data" / "backups" / "tampered.zip"
with zipfile.ZipFile(src / "data" / "backups" / r["name"]) as zin, \
        zipfile.ZipFile(tampered, "w") as zout:
    for item in zin.infolist():
        blob = zin.read(item.filename)
        if item.filename == "data/profile.json":
            blob = b'{"name": "attacker"}'
        zout.writestr(item.filename, blob)
before = (dst / "data" / "profile.json").read_bytes()
bad = backupmod.restore_backup("tampered.zip", root=dst)
check("i092 tampered backup refused, target untouched",
      not bad["ok"] and "checksum" in bad["error"]
      and (dst / "data" / "profile.json").read_bytes() == before, str(bad))
check("i092 verify_backup also refuses the tampered backup",
      not backupmod.verify_backup("tampered.zip", root=dst)["ok"])

# unlisted / missing / zip-slip entries are all refused before any write
def craft(name, entries, manifest_files):
    p = dst / "data" / "backups" / name
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(backupmod.MANIFEST,
                   json.dumps({"kind": "private-backup", "version": 1, "files": manifest_files}))
        for arc, blob in entries:
            z.writestr(arc, blob)
    return backupmod.restore_backup(name, root=dst)

entry = lambda arc, blob: {"path": arc, "bytes": len(blob),
                           "sha256": hashlib.sha256(blob).hexdigest()}
check("i092 zip-slip refused",
      not craft("evil.zip", [("../escape.txt", b"boom")],
                [entry("../escape.txt", b"boom")])["ok"]
      and not (dst / "escape.txt").exists())
check("i092 unlisted file refused",
      not craft("unlisted.zip", [("data/profile.json", b"{}"), ("data/extra.json", b"{}")],
                [entry("data/profile.json", b"{}")])["ok"])
check("i092 missing listed file refused",
      not craft("missing.zip", [("data/profile.json", b"{}")],
                [entry("data/profile.json", b"{}"), entry("data/gone.json", b"{}")])["ok"])
check("i092 manifest without checksums refused",
      not craft("nomanifest.zip", [("data/profile.json", b"{}")], [])["ok"])
check("i092 restore refuses paths, not names",
      not backupmod.restore_backup("../x.zip", root=dst)["ok"])
check("i092 no tmp litter after restores", not list(dst.rglob("*.tmp-*")))

# wiring: recovery + verify are reachable from the app/UI, not just the modules
app_src = (HERE / "app.py").read_text(encoding="utf-8")
html = (HERE / "index.html").read_text(encoding="utf-8")
check("i091 recovery wired: endpoint + Restore buttons",
      "/api/tasks/" in app_src and "tasks.recover" in app_src
      and "tRecover('salvage')" in html and "tRecover('empty')" in html)
check("i092 verify wired: endpoint + Verify button",
      "/api/backup/verify" in app_src and "backupVerify" in html)

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)} ({'ok' if not fails else len(fails)})")
sys.exit(1 if fails else 0)
