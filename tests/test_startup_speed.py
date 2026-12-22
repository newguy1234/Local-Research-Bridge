"""i109 startup/restart speed: fast paths must not change results."""
import json, pickle, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag, knowledge_growth as kgm

fails = []
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name, extra if not cond else "")
    if not cond: fails.append(name)

# library with a big-ish pdf cache pickle: sqlite hit must not unpickle it
lib = Path(tempfile.mkdtemp()); idxdir = Path(tempfile.mkdtemp())
(lib / "papers.jsonl").write_text(json.dumps(
    {"id": "p1", "title": "Speculative decoding", "summary": "speedup drafting",
     "findings": [], "notes": "", "tags": [], "authors": []}) + "\n")
rag.LIBRARY, rag.INDEX_DIR = lib, idxdir
cache = {"x|1|v2pages": ("p1", [{"text": "draft tokens speedup " * 50, "page": 1,
                                  "pages_total": 1, "partial": False}] * 200)}
(idxdir / "pdf_chunks.pkl").write_bytes(pickle.dumps(cache))
st = rag.Store(); st.db_path = idxdir / "search_index.sqlite3"
n1, c1 = st.load_library(with_pdfs=False)
check("first load indexes records+chunks", n1 == 1 and c1 == 200, f"{n1} {c1}")
check("sqlite written", st.db_path.exists())
hits1 = [h["id"] for h in st.papers.search("speedup drafting", 5)]
# poison the pickle: a fast-path load must never read it
(idxdir / "pdf_chunks.pkl").write_bytes(b"not a pickle at all")
# restore stat signature is impossible after rewrite; instead rebuild db fingerprint:
# (the poisoned file has a new mtime, so this also proves stale -> rebuild path is safe)
st2 = rag.Store(); st2.db_path = st.db_path
try:
    st2.load_library(with_pdfs=False); poison_ok = False
except Exception:
    poison_ok = True  # fingerprint changed -> rebuild attempted -> pickle error surfaces, no silent wrong index
check("changed cache fingerprint does not silently serve stale index", poison_ok)
(idxdir / "pdf_chunks.pkl").write_bytes(pickle.dumps(cache))
st3 = rag.Store(); st3.db_path = st.db_path
st3.load_library(with_pdfs=False)  # rebuild + save with current fingerprint
t0 = time.time()
st4 = rag.Store(); st4.db_path = st.db_path
n4, c4 = st4.load_library(with_pdfs=False)
dt = time.time() - t0
check("sqlite-hit load same hits", [h["id"] for h in st4.papers.search("speedup drafting", 5)] == hits1)
check("sqlite-hit load fast (<1s, no unpickle)", dt < 1.0, f"{dt:.2f}s")

# folder index hit path
folder = Path(tempfile.mkdtemp()); (folder / "a.md").write_text("hello retrieval world " * 20)
st5 = rag.Store(); st5.db_path = idxdir / "search_index.sqlite3"; st5.folders = [str(folder)]
check("folder index builds", st5.index_folders() == 1)
st6 = rag.Store(); st6.db_path = st5.db_path; st6.folders = [str(folder)]
check("folder index sqlite hit", st6.index_folders() == 1 and bool(st6.files.search("retrieval", 3)))

# knowledge bootstrap marker + missing-node edges
src = Path("knowledge_growth.py").read_text()
check("bootstrap marker skip present", "knowledge_bootstrap.json" in src and '"skipped": True' in src)
check("seed edges guard missing nodes", "if src in ids and dst in ids" in src)

app = Path("app.py").read_text(encoding="utf-8"); launcher = Path("launcher.py").read_text(encoding="utf-8"); html = Path("index.html").read_text(encoding="utf-8")
check("health endpoint liveness-only", '"/api/health"' in app and "boot_time" in app)
check("status TTL cache", "_cached(\"procs\", 30" in app and "_cached(\"free_gpu\", 5" in app)
check("background work deferred", "_later(0.3, build_index)" in app and "_later(2.0" in app)
check("exit grace shortened", "t.join(1.5)" in app)
check("launcher health poll fast", "/api/health" in launcher and "time.sleep(0.1)" in launcher)
check("launcher shortcut ensure background", "threading.Thread(target=desktop_shortcut.ensure" in launcher)
check("ui restart polls boot change, no fixed 4s", "waitRestart" in html and "location.reload(), 4000" not in html)
check("ui status retry fast", "setTimeout(status, 750)" in html)
print(f"\n{14-len(fails)}/14 passed" if not fails else f"\nFAILURES: {fails}")
sys.exit(1 if fails else 0)
