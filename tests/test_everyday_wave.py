"""Tests/git/everyday wave: i039 page citations + partly-indexed warning,
i045 SQLite-persisted search index, i049 timer isolation (never the real
Windows wake task), i054 full AGPL + LICENSE allowlist, i057 AI session
branches, i076 private backup/restore. All temp folders, no private files."""
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ["BRIDGE_NO_WAKE"] = "1"
_TMP = Path(tempfile.mkdtemp())
os.environ["BRIDGE_TASKS_FILE"] = str(_TMP / "tasks.json")
os.environ["BRIDGE_TASK_RESULTS"] = str(_TMP / "results")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import backup as backupmod
import git_publish as gp
import rag
import tasks
from fixtures_sample import long_pdf, sample_library, sample_pdf

fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f" {extra}" if extra and not cond else ""))
    if not cond:
        fails.append(name)


# ---- i049: timers isolated, schtasks never called
check("i049 tasks file is temp", str(tasks.FILE).startswith(str(_TMP)), str(tasks.FILE))
calls = []
real_run = tasks.subprocess.run
tasks.subprocess.run = lambda *a, **k: calls.append(a)
try:
    t = tasks.add("isolation test", "in 9h", prompt="x", device="cpu")
    tasks.cancel(t["id"])
    check("i049 set_wake is a no-op under BRIDGE_NO_WAKE", tasks.set_wake() is None)
finally:
    tasks.subprocess.run = real_run
check("i049 schtasks never called", not calls, str(calls))

# ---- i054: full AGPL text + allowlist
lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
check("i054 LICENSE is the full AGPL-3.0 text",
      len(lic) > 30000 and "TERMS AND CONDITIONS" in lic and "END OF TERMS AND CONDITIONS" in lic)
check("i054 LICENSE names the PyMuPDF dual licence", "PyMuPDF" in lic and "commercial" in lic)
inc, exc, blocked = gp.classify([("??", "LICENSE"), ("??", "docs/AI_SESSIONS.md"),
                                 ("??", "data/backups/x.zip"), ("??", "backup.zip"),
                                 ("??", "index/search_index.sqlite3"), ("??", "folders.json")])
check("i054 LICENSE + docs would be committed", "LICENSE" in inc and "docs/AI_SESSIONS.md" in inc, str(inc))
check("i076 backups/index/settings never committed",
      not any(x in inc for x in ("data/backups/x.zip", "backup.zip",
                                 "index/search_index.sqlite3", "folders.json")), str(inc))

# ---- i057: session branch naming/advice/tooling (fake git runner)
import datetime
check("i057 branch name", gp.session_branch_name("Tests Git!", datetime.date(2026, 12, 22))
      == "ai/20261222-tests-git")
check("i057 main gets advice", "own branch" in gp.branch_advice("main"))
check("i057 ai branch advice", "merge to main" in gp.branch_advice("ai/20261222-x"))


class FakeGit:
    def __init__(self, dirty=False):
        self.dirty, self.cmds = dirty, []

    def __call__(self, argv, **kw):
        self.cmds.append(argv)
        args = argv[3:]  # git -C <here> ...

        class R:
            returncode, stdout, stderr = 0, "", ""
        r = R()
        if args[:2] == ["rev-parse", "--is-inside-work-tree"]:
            r.stdout = "true"
        elif args[:2] == ["symbolic-ref", "--short"]:
            r.stdout = "main"
        elif args[0] == "status":
            r.stdout = " M app.py" if self.dirty else ""
        elif args[:2] == ["rev-parse", "--verify"]:
            r.returncode = 1  # branch does not exist yet
        return r


fake = FakeGit()
r = gp.start_session_branch("tests git", runner=fake, today=datetime.date(2026, 12, 22))
check("i057 start branch creates ai/...", r["ok"] and r["branch"] == "ai/20261222-tests-git"
      and any(c[3:] == ["checkout", "-b", "ai/20261222-tests-git"] for c in fake.cmds), str(r))
r = gp.start_session_branch("x", runner=FakeGit(dirty=True))
check("i057 refuses with tracked changes in flight", not r["ok"] and "uncommitted" in r["error"])

# ---- i039: page citations + partly-indexed warning
pdf = sample_pdf()
chunks = rag.pdf_chunks(pdf)
check("i039 chunks carry pages", chunks and all(c["page"] for c in chunks)
      and any(c["page"] == 6 for c in chunks))
check("i039 short PDF not partial", not any(c["partial"] for c in chunks))
long = long_pdf(pages=65)
lchunks = rag.pdf_chunks(long)
check("i039 >60p PDF is partial, capped at 60", lchunks and all(c["partial"] for c in lchunks)
      and max(c["page"] for c in lchunks) == 60 and lchunks[0]["pages_total"] == 65)
hit = {"id": "x", "title": "Long", "source": "PDF p. 3", "score": 1.0, "text": "speedup",
       "page": 3, "pages_total": 65, "partial": True}
out = rag.fmt_hits([hit])
check("i039 hit cites page + warns partly indexed",
      "cite: p. 3" in out and "partly indexed: first 60 of 65 pages" in out, out)
check("i039 pdf_text discloses truncation", "partly read" in rag.pdf_text(long))

# ---- i045: SQLite persistence (load == rebuild, stale fingerprint rebuilds)
lib, _ = sample_library()
rag.LIBRARY = lib
rag.INDEX_DIR = Path(tempfile.mkdtemp())
store = rag.Store()
store.db_path = rag.INDEX_DIR / "search_index.sqlite3"
n1, c1 = store.load_library(with_pdfs=True)
hits1 = store.papers.search("speculative decoding speedup", 5)
check("i045 first load indexes sample library", n1 == 1 and any(h.get("page") for h in hits1), str(hits1[:1]))
check("i045 sqlite index written", store.db_path.exists())
store2 = rag.Store()
store2.db_path = store.db_path
n2, c2 = store2.load_library(with_pdfs=True)
hits2 = store2.papers.search("speculative decoding speedup", 5)
check("i045 second load from SQLite, same hits",
      [h["id"] for h in hits1] == [h["id"] for h in hits2]
      and [h.get("page") for h in hits1] == [h.get("page") for h in hits2])
check("i045 stale fingerprint is rejected",
      rag.BM25.load_sqlite(store.db_path, "papers", "stale") is None)
check("i045 corrupt db rebuilds (None, no crash)",
      rag.BM25.load_sqlite(sample_pdf(), "papers", "x") is None)

# ---- i076: backup/restore round-trip, secrets excluded, zip-slip refused
root = Path(tempfile.mkdtemp())
(root / "data" / "goals" / "g1").mkdir(parents=True)
(root / "data" / "memory.jsonl").write_text('{"text": "remember this"}\n')
(root / "data" / "settings.json").write_text('{"library": "x"}')
(root / "data" / "goals" / "g1" / "goal.json").write_text('{"goal": "demo"}')
(root / "data" / "tasks.json").write_text("[]")
(root / "folders.json").write_text('["C:/papers"]')
(root / "mcp_servers.json").write_text('{"secret": "nope"}')
(root / "data" / ".env").write_text("KEY=nope")
ui = {"history": [{"role": "user", "content": "hello chat"}], "settings": {"model": "m"}}
r = backupmod.create_backup(root=root, ui_state=ui)
check("i076 backup created in data/backups", r["ok"] and Path(r["path"]).parent == root / "data" / "backups")
names = zipfile.ZipFile(r["path"]).namelist()
check("i076 backup holds chats/memory/goals/settings",
      all(x in names for x in ("ui-state.json", "data/memory.jsonl", "data/settings.json",
                               "data/goals/g1/goal.json", "folders.json")), str(names))
check("i076 secrets never in backup",
      not any("mcp_servers" in x or ".env" in x for x in names), str(names))
(root / "data" / "memory.jsonl").write_text('{"text": "changed"}\n')
rr = backupmod.restore_backup(r["name"], root=root)
check("i076 restore round-trips + returns chats",
      rr["ok"] and "remember this" in (root / "data" / "memory.jsonl").read_text()
      and rr["ui_state"]["history"][0]["content"] == "hello chat", str(rr))
check("i076 pre-restore backup saved", (root / "data" / "backups" / rr["pre_restore_backup"]).exists())
check("i076 restore refuses paths", not backupmod.restore_backup("../x.zip", root=root)["ok"])
evil = root / "data" / "backups" / "evil.zip"
with zipfile.ZipFile(evil, "w") as z:
    z.writestr(backupmod.MANIFEST, json.dumps({"kind": "private-backup", "files": []}))
    z.writestr("../escape.txt", "boom")
check("i076 zip-slip refused", not backupmod.restore_backup("evil.zip", root=root)["ok"]
      and not (root / "escape.txt").exists())

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
