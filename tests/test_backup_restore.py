"""i092: backup/restore for real.

Build a personal-data tree in a temp folder, back it up, restore the zip
into a second EMPTY temp folder, and byte-compare every file (chats via
ui_state, memory, goals, timers, settings, improvements, folders.json).
Also: secrets/scratch are excluded by design and asserted absent, a
damaged backup is refused before anything is written, and a corrupt
timers file is repaired by restoring (the i091 restore flow).
All temp folders; no private files, no network, no wake task.
Run: python tests/test_backup_restore.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Point the timers module at the restore target before importing it, so the
# corrupt-timers phase below exercises the real load path in isolation.
DEST = Path(tempfile.mkdtemp())
os.environ["BRIDGE_NO_WAKE"] = "1"
os.environ["BRIDGE_TASKS_FILE"] = str(DEST / "data" / "tasks.json")
os.environ["BRIDGE_TASK_RESULTS"] = str(DEST / "data" / "task_results")

import backup as backupmod  # noqa: E402
import tasks  # noqa: E402

fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f" {extra}" if extra and not cond else ""))
    if not cond:
        fails.append(name)


def tree(root, skip_top=("backups",)):
    """{relative posix path: bytes} for every file under root/data + folders.json,
    skipping data/backups (where backup zips themselves live)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if len(rel.parts) > 1 and rel.parts[0] == "data" and rel.parts[1] in skip_top:
            continue
        out[rel.as_posix()] = p.read_bytes()
    return out


# ---- source tree: everything personal the app keeps, plus excluded items
src = Path(tempfile.mkdtemp())
files = {
    "data/memory.jsonl": b'{"text": "remember this \\u00e9"}\n{"text": "second"}\n',
    "data/profile.json": b'{"name": "sample", "level": "standard"}',
    "data/settings.json": b'{"library": "PaperLibrary", "model": "muse-glimmer-1.5"}',
    "data/improvements.json": json.dumps(
        [{"id": "i001", "status": "done", "note": "n"}]).encode(),
    "data/tasks.json": json.dumps(
        [{"id": "t1", "title": "knowledge growth", "due": "2026-12-23T04:30:00",
          "status": "waiting", "runs": [], "repeat_minutes": 1440},
         {"id": "t2", "title": "caf\u00e9 timer", "due": "2026-12-23T09:00:00",
          "status": "waiting", "runs": []}], indent=1).encode("utf-8"),
    "data/goals/g1/goal.json": b'{"goal": "demo", "round": 43}',
    "data/goals/g1/journal.md": "# round 43\ncaf\u00e9 notes\n".encode("utf-8"),
    "data/goals/g1/deep/nested/scores.csv": b"fold,score\n0,0.61\n1,0.62\n",
    "data/goals/g1/empty.txt": b"",
    "data/blob.bin": bytes(range(256)) * 64,  # binary survives byte-for-byte
    "data/unicod\u00e9-name.json": b'{"ok": true}',
    "folders.json": b'["C:/papers", "D:/more papers"]',
}
for rel, blob in files.items():
    p = src / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(blob)
(src / "data" / "goals" / "empty-goal").mkdir(parents=True)  # empty dir

excluded = {
    "mcp_servers.json": b'{"secret": "nope"}',          # secrets: never backed up
    "data/.env": b"KEY=nope",
    "data/bridge.log": b"log noise\n",                  # logs excluded by design
    "data/tmp123/scratch.txt": b"scratch",              # temp folders excluded
    "data/browser_profile/cookies.txt": b"cookies",     # browser profile excluded
    "data/backups/old.zip": b"PK\x03\x04old",           # nested backups excluded
}
for rel, blob in excluded.items():
    p = src / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(blob)

ui = {"history": [{"role": "user", "content": "hello chat \u00e9"},
                  {"role": "assistant", "content": "hi"}],
      "settings": {"model": "muse-glimmer-1.5", "level": "standard"}}

r = backupmod.create_backup(root=src, ui_state=ui)
check("i092 backup created", r["ok"] and Path(r["path"]).is_file(), str(r))
names = zipfile.ZipFile(r["path"]).namelist()
check("i092 backup holds every personal file",
      all(rel in names for rel in files) and "ui-state.json" in names, str(names))
check("i092 secrets/scratch/logs/profile/nested-zip excluded",
      not any(x in names for x in excluded)
      and not any("mcp_servers" in n or ".env" in n for n in names), str(names))
manifest = json.loads(zipfile.ZipFile(r["path"]).read(backupmod.MANIFEST))
check("i092 manifest hashes match the source files",
      all(hashlib.sha256(files[e["path"]]).hexdigest() == e["sha256"]
          for e in manifest["files"] if e["path"] in files)
      and {e["path"] for e in manifest["files"]}
      == set(files) | {"ui-state.json"}, str(manifest)[:400])

# ---- restore into an EMPTY folder and compare every file
(DEST / "data" / "backups").mkdir(parents=True)
shutil.copy(r["path"], DEST / "data" / "backups" / r["name"])
rr = backupmod.restore_backup(r["name"], root=DEST)
check("i092 restore into empty folder ok", rr["ok"], str(rr))
check("i092 restored count = personal files", rr.get("restored") == len(files), str(rr))
want = {rel: blob for rel, blob in files.items()}
got = tree(DEST)
check("i092 every restored file byte-identical, none extra/missing",
      got == want,
      f"missing={sorted(set(want) - set(got))} extra={sorted(set(got) - set(want))} "
      f"diff={[k for k in want if k in got and got[k] != want[k]]}")
check("i092 chats/settings ui_state round-trips", rr.get("ui_state") == ui, str(rr)[:200])
check("i092 empty goal folder preserved", (DEST / "data" / "goals" / "empty-goal").is_dir())
check("i092 pre-restore backup saved in the empty folder",
      (DEST / "data" / "backups" / rr["pre_restore_backup"]).is_file())
check("i092 timers file byte-identical",
      (DEST / "data" / "tasks.json").read_bytes() == files["data/tasks.json"])

# ---- damaged backup: refused before anything is written
bad_dir = Path(tempfile.mkdtemp())
(bad_dir / "data" / "backups").mkdir(parents=True)
(bad_dir / "data" / "memory.jsonl").write_bytes(b"GOOD EXISTING DATA")
with zipfile.ZipFile(r["path"]) as zin, \
        zipfile.ZipFile(bad_dir / "data" / "backups" / "damaged.zip", "w") as zout:
    for info in zin.infolist():
        blob = zin.read(info.filename)
        if info.filename == "data/memory.jsonl":
            blob = b"tampered!"  # manifest sha256 no longer matches
        zout.writestr(info.filename, blob)
rb = backupmod.restore_backup("damaged.zip", root=bad_dir)
check("i092 damaged backup refused (checksum)", not rb["ok"]
      and "damaged" in rb["error"], str(rb))
check("i092 damaged restore wrote nothing",
      (bad_dir / "data" / "memory.jsonl").read_bytes() == b"GOOD EXISTING DATA"
      and not (bad_dir / "data" / "settings.json").exists()
      and not list((bad_dir / "data" / "backups").glob("*pre-restore*")))

# ---- i091 flow: corrupt timers file repaired by restoring the backup
(DEST / "data" / "tasks.json").write_bytes(b"{corrupt timers")
loaded = tasks._load()
check("i092/i091 corrupt timers warn, never silently empty",
      loaded == [] and tasks.warning() is not None, str(tasks.warning()))
rr2 = backupmod.restore_backup(r["name"], root=DEST)
loaded = tasks._load()
check("i092/i091 restore repairs timers, warning cleared",
      rr2["ok"] and tasks.warning() is None
      and [t["id"] for t in loaded] == ["t1", "t2"]
      and loaded[0]["repeat_minutes"] == 1440, str(loaded)[:300])

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
