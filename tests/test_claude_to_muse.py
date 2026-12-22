"""Claude -> Muse generalisation: PaperLibrary default, legacy-library discovery,
missing-library warning (i078), built-in paperlib merge, no Claude connection left."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import guard
import paperlib

ok = 0
def check(name, cond):
    global ok
    assert cond, name
    ok += 1
    print("ok", name)

with tempfile.TemporaryDirectory() as td:
    home = Path(td)
    guard.HOME = home
    guard.DEFAULT_LIBRARY = home / "OneDrive" / "PaperLibrary"
    guard.SETTINGS = home / "data" / "settings.json"

    # nothing anywhere: default path, clear warning, nothing created
    guard.LIBRARY = guard.library_path()
    st = guard.library_status()
    check("default is PaperLibrary", guard.LIBRARY == guard.DEFAULT_LIBRARY)
    check("missing folder warns clearly", "not found" in st["warning"] and "Settings" in st["warning"])
    check("missing folder not created", not guard.DEFAULT_LIBRARY.exists())

    # existing library under an older name: discovered by papers.jsonl, used as-is
    legacy = home / "OneDrive" / "OldNameLibrary"
    legacy.mkdir(parents=True)
    (legacy / "papers.jsonl").write_text(json.dumps({"id": "x", "title": "T"}) + "\n", encoding="utf-8")
    guard.LIBRARY = guard.library_path()
    st = guard.library_status()
    check("legacy library discovered", guard.LIBRARY == legacy and st["legacy"])
    check("legacy warning says nothing moved", "Nothing was moved" in st["warning"])
    check("command_ok allows the discovered library name",
          guard.command_ok(f'type "C:\\Users\\u\\OneDrive\\OldNameLibrary\\papers.jsonl"')[0])
    check("command_ok still blocks other OneDrive paths",
          not guard.command_ok('type "C:\\Users\\u\\OneDrive\\Documents\\secret.txt"')[0])

    # PaperLibrary present: it wins over the legacy folder
    guard.DEFAULT_LIBRARY.mkdir(parents=True)
    (guard.DEFAULT_LIBRARY / "papers.jsonl").write_text("", encoding="utf-8")
    guard.LIBRARY = guard.library_path()
    check("PaperLibrary wins when present", guard.LIBRARY == guard.DEFAULT_LIBRARY)
    check("no warning for a healthy library", guard.library_status()["warning"] == "")

    # configured path wins over both, and a missing configured path warns
    guard.SETTINGS.parent.mkdir(parents=True)
    guard.SETTINGS.write_text(json.dumps({"library": str(legacy)}), encoding="utf-8")
    guard.LIBRARY = guard.library_path()
    check("configured library wins", guard.LIBRARY == legacy and not guard.library_status()["legacy"])

    # paperlib: add, merge preserving unknown fields, search, lock cleanup
    lib = home / "lib"
    lib.mkdir()
    with paperlib.Lock(paperlib.db_path(lib)):
        papers = paperlib.load(lib)
        s, r = paperlib.add_record(papers, {"title": "A Paper", "arxiv": "2401.00001v2",
                                            "summary": "short", "tags": ["a"], "private_field": 7})
        paperlib.save(papers, lib)
    check("add + id from arxiv", s == "added" and r["id"] == "arxiv:2401.00001")
    with paperlib.Lock(paperlib.db_path(lib)):
        papers = paperlib.load(lib)
        s, r = paperlib.add_record(papers, {"title": "A Paper", "arxiv": "2401.00001",
                                            "summary": "a much longer summary", "tags": ["b"]})
        paperlib.save(papers, lib)
    check("merge updates, keeps unknown field, unions tags",
          s == "updated" and r["private_field"] == 7 and r["tags"] == ["a", "b"]
          and r["summary"] == "a much longer summary" and len(paperlib.load(lib)) == 1)
    check("search finds it", paperlib.search("paper", lib)[0]["id"] == "arxiv:2401.00001")
    check("lock file cleaned up", not Path(str(paperlib.db_path(lib)) + ".lock").exists())
    check("pdf_name is safe", paperlib.pdf_name({"authors": ["Jane Doe"], "year": "2024",
                                                "title": "A Paper: Results!"}) == "Doe2024_a-paper-results.pdf")

# no Claude connection / branding left in the public app files
root = Path(__file__).resolve().parent.parent
public = ["app.py", "index.html", "guard.py", "reader.py", "websave.py", "skills.py",
          "discover.py", "library_graph.py", "mcp_server.py", "MCP.md", "README.md",
          "goals.py", "knowledge_growth.py", "integrity.py", "paperlib.py"]
for name in public:
    text = (root / name).read_text(encoding="utf-8", errors="replace").lower()
    check(f"no claude in {name}", "claude" not in text and "anthropic" not in text)
    check(f"no personal name/path in {name}",
          all(w not in text for w in ("psypc2", "petruhack", "langcode")))
check("harness renamed", (root / "harnesses" / "coder-handoff.json").exists()
      and not (root / "harnesses" / "claude-coder.json").exists())

print(f"{ok} checks passed")
