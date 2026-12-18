"""Local search (RAG) without any extra model: BM25 keyword ranking over
  * the shared paper library (papers.jsonl: titles, summaries, findings, notes) and, once indexed, its PDFs' text;
  * any folders you add (code, notes, LaTeX, Markdown, PDFs).
Indexes are cached in ./index and rebuilt only for files that changed.
"""
import hashlib
import json
import math
import os
import pickle
import re
import threading

import guard
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX_DIR = HERE / "index"
INDEX_DIR.mkdir(exist_ok=True)
LIBRARY = Path(os.environ["PAPER_LIBRARY"]) if os.environ.get("PAPER_LIBRARY") else guard.library_path()
TEXT_EXT = {".py", ".md", ".txt", ".tex", ".bib", ".json", ".yaml", ".yml", ".toml", ".csv", ".sh", ".ps1", ".js",
            ".ts", ".html", ".css", ".c", ".h", ".cpp", ".java", ".rs", ".go", ".r", ".jl", ".ipynb", ".cfg", ".ini"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".ipynb_checkpoints", "index", "models", ".venv-train"}
TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
STOP = set("the a an of to in and or for on with by is are was were be as at from that this it its we our their"
           " which these those can not no into than then also using use used".split())


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


class BM25:
    def __init__(self):
        self.docs = []  # dicts: id, title, source, text
        self.tf = []
        self.df = Counter()
        self.lens = []
        self.inv = defaultdict(list)

    def add(self, doc):
        toks = tokens(doc["title"] + " " + doc["text"])
        c = Counter(toks)
        i = len(self.docs)
        self.docs.append(doc)
        self.tf.append(c)
        self.lens.append(len(toks))
        for t in c:
            self.df[t] += 1
            self.inv[t].append(i)

    def search(self, query, k=8, k1=1.4, b=0.75):
        if not self.docs:
            return []
        n, avg = len(self.docs), (sum(self.lens) / len(self.lens)) or 1
        score = defaultdict(float)
        for t in set(tokens(query)):
            if t not in self.df:
                continue
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for i in self.inv[t]:
                f = self.tf[i][t]
                score[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self.lens[i] / avg))
        best = sorted(score.items(), key=lambda x: -x[1])[:k]
        return [dict(self.docs[i], score=round(s, 2)) for i, s in best]


def chunk(text, size=1200, overlap=200):
    text = re.sub(r"[ \t]+", " ", text)
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out or [""]


def pdf_text(path, max_pages=60, page_start=1):
    from pypdf import PdfReader
    try:
        r = PdfReader(str(path))
        s = max(1, int(page_start))
        return "\n".join((p.extract_text() or "") for p in r.pages[s - 1:s - 1 + int(max_pages)])
    except Exception as e:
        return f"[could not read PDF: {e}]"


class Store:
    """Two indexes: 'papers' (library records + PDF chunks) and 'files' (your folders)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.papers = BM25()
        self.files = BM25()
        self.records = {}
        self.folders = []
        self.status = "starting"
        self.cfg_path = HERE / "folders.json"
        if self.cfg_path.exists():
            self.folders = json.loads(self.cfg_path.read_text(encoding="utf-8"))

    # ---------- paper library ----------
    def load_library(self, with_pdfs=False, progress=None):
        idx = BM25()
        recs, private = {}, set()
        src = LIBRARY / "papers.jsonl"
        if src.exists():
            for line in src.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if guard.private_paper(r):  # university/PhD work: hidden from the agent
                    private.add(r["id"])
                    continue
                recs[r["id"]] = r
                body = " ".join([r.get("summary") or "", " ".join(r.get("findings") or []), r.get("notes") or "",
                                 " ".join(r.get("tags") or []), " ".join(r.get("authors") or [])[:400]])
                idx.add({"id": r["id"], "title": r.get("title") or r["id"], "source": "library record",
                         "year": r.get("year", ""), "text": body})
        pdf_cache = INDEX_DIR / "pdf_chunks.pkl"
        cache = pickle.loads(pdf_cache.read_bytes()) if pdf_cache.exists() else {}
        if with_pdfs:
            pdfs = [(rid, r["library_pdf"]) for rid, r in recs.items() if r.get("library_pdf") and Path(r["library_pdf"]).exists()]
            for n, (rid, p) in enumerate(pdfs):
                key = f"{p}|{os.path.getmtime(p)}"
                if key not in cache:
                    cache[key] = (rid, chunk(pdf_text(p)))
                if progress and n % 20 == 0:
                    progress(f"reading PDFs {n}/{len(pdfs)}")
            pdf_cache.write_bytes(pickle.dumps(cache))
        for key, (rid, chunks) in cache.items():
            if rid in private or rid not in recs:
                continue
            title = (recs.get(rid) or {}).get("title") or rid
            for j, c in enumerate(chunks):
                idx.add({"id": rid, "title": title, "source": f"PDF part {j + 1}/{len(chunks)}", "text": c})
        with self.lock:
            self.papers, self.records = idx, recs
        return len(recs), sum(len(c) for _, c in cache.values())

    # ---------- folders ----------
    def add_folder(self, folder):
        folder = str(Path(folder).resolve())
        od = [str(Path(os.environ[k]).resolve()).lower() for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial") if os.environ.get(k)]
        pdfs = str((LIBRARY / "pdfs").resolve()).lower()
        f = folder.lower()
        if any(f == o or f.startswith(o + os.sep) for o in od) and not (f == pdfs or f.startswith(pdfs + os.sep)):
            raise PermissionError("OneDrive is limited to the paper library's PDF folder")
        if folder not in self.folders:
            self.folders.append(folder)
            self.cfg_path.write_text(json.dumps(self.folders, indent=1), encoding="utf-8")

    def remove_folder(self, folder):
        self.folders = [f for f in self.folders if f != folder]
        self.cfg_path.write_text(json.dumps(self.folders, indent=1), encoding="utf-8")

    def index_folders(self, progress=None, max_mb=2):
        idx = BM25()
        cache_p = INDEX_DIR / "file_chunks.pkl"
        cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
        new_cache, n = {}, 0
        for root in self.folders:
            for dp, dns, fns in os.walk(root):
                dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith(".")]
                for fn in fns:
                    p = Path(dp) / fn
                    ext = p.suffix.lower()
                    if ext not in TEXT_EXT and ext != ".pdf":
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_size > max_mb * 2**20:
                        continue
                    key = f"{p}|{st.st_mtime}"
                    if key in cache:
                        chunks = cache[key]
                    else:
                        txt = pdf_text(p) if ext == ".pdf" else p.read_text(encoding="utf-8", errors="replace")
                        chunks = chunk(txt)
                    new_cache[key] = chunks
                    for j, c in enumerate(chunks):
                        idx.add({"id": str(p), "title": p.name, "source": f"part {j + 1}/{len(chunks)}", "text": c})
                    n += 1
                    if progress and n % 200 == 0:
                        progress(f"indexing files: {n}")
        cache_p.write_bytes(pickle.dumps(new_cache))
        with self.lock:
            self.files = idx
        return n

    def allowed(self, path):
        p = str(Path(path).resolve()).lower()
        roots = [f.lower() for f in self.folders] + [str((LIBRARY / "pdfs").resolve()).lower()]
        roots.append(str(Path(__file__).resolve().parent).lower())  # the app's own folder: it may read and edit itself
        return any(p == r or p.startswith(r.rstrip("\\/") + os.sep) for r in roots)


def fmt_hits(hits, width=700):
    if not hits:
        return "No matches."
    out = []
    for h in hits:
        t = re.sub(r"\s+", " ", h["text"])[:width]
        pdf_line = f"\npdf: {h['pdf']}" if h.get("pdf") else ""
        out.append(f"[{h['id']}] {h['title']} ({h['source']}, score {h['score']}){pdf_line}\n{t}")
    return "\n\n".join(out)


# ---------- from agentic-law (METHODS_WHAT_WORKED): multi-query fusion and extractive compression ----------
def search_multi(index, queries, k=8, per=20):
    """Reciprocal-rank fusion of several queries (one paper/file counted once, best part kept)."""
    score, best = defaultdict(float), {}
    for q in queries:
        for r, h in enumerate(index.search(q, per)):
            key = (h["id"], h["source"])
            score[key] += 1 / (60 + r)
            best.setdefault(key, h)
    ranked = sorted(score, key=lambda x: -score[x])
    out, seen = [], set()
    for key in ranked:
        if key[0] in seen:
            continue
        seen.add(key[0])
        out.append(dict(best[key], score=round(score[key] * 100, 2)))
        if len(out) >= k:
            break
    return out


SENT = re.compile(r"(?<=[.!?])\s+")


def compress(hits, query, keep_sentences=4, drop_frac=0.3):
    """Lossless repeated-sentence removal, keep each hit's sentences that share most words with the query,
    and drop the least relevant 30% of hits (agentic-law: context -30% with no accuracy loss)."""
    qt = set(tokens(query))
    seen, out = set(), []
    for h in hits[:max(1, int(round(len(hits) * (1 - drop_frac))))]:
        sents = [s.strip() for s in SENT.split(re.sub(r"\s+", " ", h["text"])) if s.strip()]
        sents = [s for s in sents if not (s.lower() in seen or seen.add(s.lower()))]
        ranked = sorted(range(len(sents)), key=lambda i: -len(qt & set(tokens(sents[i]))))[:keep_sentences]
        out.append(dict(h, text=" ".join(sents[i] for i in sorted(ranked))))
    return out
