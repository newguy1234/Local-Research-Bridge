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


CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df]+")
CJK_STOP = set("的了是在和有我你他她它们這这那個个也都就不嗎吗呢吧啊嘅咗喺唔佢哋係")


def cjk_tokens(text):
    """Chinese has no spaces: index each character run as single characters plus overlapping pairs (bigrams),
    the standard trick for keyword search over Chinese (Mandarin or Cantonese, Simplified or Traditional)."""
    out = []
    for run in CJK.findall(text):
        out += [c for c in run if c not in CJK_STOP]
        out += [run[i:i + 2] for i in range(len(run) - 1)]
    return out


def tokens(text):
    low = text.lower()
    toks = [t for t in TOKEN.findall(low) if t not in STOP and len(t) > 1]
    return toks + cjk_tokens(low) if CJK.search(low) else toks


CANTONESE = re.compile(r"[嘅咗喺哋嘢啲冇乜嚟噉咁畀俾睇咩唔佢]|点解|點解|边度|邊度|而家|系咪|係咪|唔该|唔該")
TRAD_ONLY = re.compile(r"[這個們說會為們來時國學們與麼還進對開關經過認問題]")


def lang_of(text):
    """'yue' (Cantonese), 'zh-Hant', 'zh-Hans' or '' from the characters a message uses."""
    cjk = sum(len(r) for r in CJK.findall(text or ""))
    if cjk < 2 or cjk < 0.15 * len(re.sub(r"\s", "", text)):
        return ""
    if CANTONESE.search(text):
        return "yue"
    return "zh-Hant" if TRAD_ONLY.search(text) else "zh-Hans"


LANG_RULE = {
    "yue": "The user writes in Cantonese. Reply in spoken-style written Cantonese (廣東話口語, Traditional characters) for the "
           "whole answer, NOT standard written Chinese: use 係 not 是, 嘅 not 的, 佢/佢哋 not 他/他們, 唔 not 不, 冇 not 沒有, "
           "咗 for completed actions, 喺 not 在, 呢個/嗰個 not 這個/那個, 點解 not 為什麼. Example: not 「這是因為模型沒有找到正確的資料」 "
           "but 「呢個係因為個模型冇搵到啱嘅資料」. Keep paper titles, ids, code and technical terms as they are.",
    "zh-Hant": "The user writes in Chinese with Traditional characters. Reply in Mandarin Chinese using Traditional characters "
               "(繁體中文) for the whole answer, even when the sources are in English. Keep paper titles, ids and code as they are.",
    "zh-Hans": "The user writes in Mandarin Chinese. Reply in Simplified Chinese (简体中文) for the whole answer, even when the "
               "sources are in English. Keep paper titles, ids and code as they are.",
}
LANG_NUDGE = {  # appended to the latest user message as sent to the model (not stored): the most recent instruction wins
    "yue": "\n\n（請用廣東話口語回答：係、嘅、佢哋、唔、冇、咗、喺、呢個。）",
    "zh-Hant": "\n\n（請用繁體中文回答。）",
    "zh-Hans": "\n\n（请用简体中文回答。）",
}
CROSS_LINGUAL = ("The paper library is mostly in English: when the question is in Chinese, call search_papers with English "
                 "keywords as query and the Chinese wording in more_queries.")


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

    # ---- i045: persist the built index in SQLite. Rebuilding tokenised every
    # chunk at launch (~20 s for 131k chunks); loading postings does not.
    def save_sqlite(self, db_path, name, fingerprint):
        import sqlite3
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db_path)
        try:
            con.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA temp_store=MEMORY;")
            con.executescript(
                "CREATE TABLE IF NOT EXISTS meta(name TEXT PRIMARY KEY, fingerprint TEXT, docs INTEGER);"
                "CREATE TABLE IF NOT EXISTS docs(idx TEXT, n INTEGER, doc TEXT, len INTEGER);"
                "CREATE TABLE IF NOT EXISTS postings(idx TEXT, term TEXT, n INTEGER, tf INTEGER);")
            con.execute("DELETE FROM docs WHERE idx=?", (name,))
            con.execute("DELETE FROM postings WHERE idx=?", (name,))
            con.executemany("INSERT INTO docs VALUES (?,?,?,?)",
                            [(name, i, json.dumps(d, ensure_ascii=False), self.lens[i])
                             for i, d in enumerate(self.docs)])
            con.executemany("INSERT INTO postings VALUES (?,?,?,?)",
                            [(name, t, i, c) for i, tf in enumerate(self.tf) for t, c in tf.items()])
            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?,?)",
                        (name, fingerprint, len(self.docs)))
            con.executescript("CREATE INDEX IF NOT EXISTS docs_idx ON docs(idx,n);"
                              "CREATE INDEX IF NOT EXISTS postings_idx ON postings(idx,term);")
            con.commit()
        finally:
            con.close()

    @classmethod
    def load_sqlite(cls, db_path, name, fingerprint):
        """The persisted index, or None if absent/stale/corrupt (caller rebuilds)."""
        import sqlite3
        if not Path(db_path).exists():
            return None
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT fingerprint, docs FROM meta WHERE name=?", (name,)).fetchone()
                if not row or row[0] != fingerprint:
                    return None
                idx = cls()
                rows = con.execute("SELECT n, doc, len FROM docs WHERE idx=? ORDER BY n", (name,)).fetchall()
                if len(rows) != row[1]:
                    return None
                idx.docs = [json.loads(d) for _, d, _ in rows]
                idx.lens = [ln for _, _, ln in rows]
                idx.tf = [Counter() for _ in rows]
                for term, n, tf in con.execute("SELECT term, n, tf FROM postings WHERE idx=?", (name,)):
                    if 0 <= n < len(rows):
                        idx.tf[n][term] = tf
                        idx.df[term] += 1
                        idx.inv[term].append(n)
                return idx
            finally:
                con.close()
        except Exception:
            return None  # corrupt/old index file: rebuild, never crash search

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


class SqliteBM25:
    """i109: query the persisted index in place instead of loading every
    doc/posting into memory at startup (131k chunks took seconds and the
    background rebuild starved the UI). Only query-term postings are read;
    .docs still materialises on demand for callers that really need it."""

    def __init__(self, db_path, name, fingerprint, n_docs):
        self.db_path, self.name, self.fingerprint = Path(db_path), name, fingerprint
        self._n, self._avg, self._docs = n_docs, None, None

    @classmethod
    def open(cls, db_path, name, fingerprint):
        import sqlite3
        if not Path(db_path).exists():
            return None
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT fingerprint, docs FROM meta WHERE name=?", (name,)).fetchone()
            finally:
                con.close()
            return cls(db_path, name, fingerprint, row[1]) if row and row[0] == fingerprint else None
        except Exception:
            return None

    def __len__(self):
        return self._n

    @property
    def docs(self):
        if self._docs is None:
            idx = BM25.load_sqlite(self.db_path, self.name, self.fingerprint)
            self._docs = idx.docs if idx else []
        return self._docs

    def search(self, query, k=8, k1=1.4, b=0.75):
        import sqlite3
        if not self._n:
            return []
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            if self._avg is None:
                self._avg = con.execute("SELECT AVG(len) FROM docs WHERE idx=?",
                                        (self.name,)).fetchone()[0] or 1
            score = defaultdict(float)
            for t in set(tokens(query)):
                rows = con.execute(
                    "SELECT p.n, p.tf, d.len FROM postings p JOIN docs d "
                    "ON d.idx=p.idx AND d.n=p.n WHERE p.idx=? AND p.term=?",
                    (self.name, t)).fetchall()
                if not rows:
                    continue
                idf = math.log(1 + (self._n - len(rows) + 0.5) / (len(rows) + 0.5))
                for n, tf, ln in rows:
                    score[n] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * ln / self._avg))
            best = sorted(score.items(), key=lambda x: -x[1])[:k]
            if not best:
                return []
            marks = ",".join("?" * len(best))
            docs = {n: json.loads(d) for n, d in con.execute(
                f"SELECT n, doc FROM docs WHERE idx=? AND n IN ({marks})",
                (self.name, *[n for n, _ in best]))}
            return [dict(docs[n], score=round(sc, 2)) for n, sc in best if n in docs]
        finally:
            con.close()


class OverlayBM25:
    """i109: persisted PDF-chunk index + fresh library-record index, merged.
    Adding papers changes papers.jsonl daily; that used to invalidate the
    whole persisted index and force a full re-tokenise + re-save of every
    PDF chunk on restart. PDF chunks are unchanged, so serve them from
    SQLite and overlay only the (small) record docs built fresh."""

    def __init__(self, base, rec_docs, valid_ids):
        self.base, self.valid = base, valid_ids
        self.rec = BM25()
        for d in rec_docs:
            self.rec.add(d)

    def __len__(self):
        return len(self.base) + len(self.rec.docs)

    @property
    def docs(self):
        return self.rec.docs + self.base.docs

    def search(self, query, k=8, k1=1.4, b=0.75):
        merged = {}
        for h in self.base.search(query, max(k * 3, k), k1, b) + self.rec.search(query, k, k1, b):
            if h.get("source") == "library record" and h["id"] not in self.valid:
                continue
            key = (h["id"], h.get("source"), h.get("page"))
            if key not in merged or h["score"] > merged[key]["score"]:
                merged[key] = h
        return sorted(merged.values(), key=lambda h: -h["score"])[:k]


def chunk(text, size=1200, overlap=200):
    text = re.sub(r"[ \t]+", " ", text)
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out or [""]


MAX_INDEX_PAGES = 60  # i039: indexing cap, always disclosed (never silent)


def pdf_pages(path, max_pages=MAX_INDEX_PAGES, page_start=1):
    """i039: [(page_number, text)] plus the PDF's total page count, so search
    hits can cite a page and a >60-page PDF is labelled partly indexed."""
    from pypdf import PdfReader
    r = PdfReader(str(path))
    total = len(r.pages)
    start = max(1, int(page_start))
    pages = [(start + i, pg.extract_text() or "")
             for i, pg in enumerate(r.pages[start - 1:start - 1 + int(max_pages)])]
    return pages, total


def pdf_chunks(path, max_pages=MAX_INDEX_PAGES):
    """Chunks that keep their page: [{text, page, pages_total, partial}].
    Chunking stays inside one page so a citation page is never wrong."""
    try:
        pages, total = pdf_pages(path, max_pages)
    except Exception as e:
        return [{"text": f"[could not read PDF: {e}]", "page": None,
                 "pages_total": 0, "partial": False}]
    partial = total > max_pages
    out = []
    for pno, text in pages:
        for c in chunk(text):
            if c.strip():
                out.append({"text": c, "page": pno, "pages_total": total, "partial": partial})
    return out or [{"text": "", "page": None, "pages_total": total, "partial": partial}]


def partial_note(pages_total, max_pages=MAX_INDEX_PAGES):
    return (f"partly indexed: first {max_pages} of {pages_total} pages only; "
            f"pages {max_pages + 1}-{pages_total} are not in the search index "
            f"(use paper_reader pages/find for them)")


def pdf_text(path, max_pages=60, page_start=1):
    try:
        pages, total = pdf_pages(path, max_pages, page_start)
    except Exception as e:
        return f"[could not read PDF: {e}]"
    text = "\n".join(t for _, t in pages)
    last = pages[-1][0] if pages else page_start
    if total > last:  # i039: say what was left out instead of truncating silently
        text += (f"\n[partly read: pages {page_start}-{last} of {total}; "
                 f"ask for page_start={last + 1} to continue]")
    return text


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
        self.db_path = INDEX_DIR / "search_index.sqlite3"  # i045 (index/ is git-excluded)
        if self.cfg_path.exists():
            self.folders = json.loads(self.cfg_path.read_text(encoding="utf-8"))

    # ---------- paper library ----------
    def load_library(self, with_pdfs=False, progress=None):
        recs, private, rec_docs = {}, set(), []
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
                rec_docs.append({"id": r["id"], "title": r.get("title") or r["id"], "source": "library record",
                                 "year": r.get("year", ""), "text": body})
        pdf_cache = INDEX_DIR / "pdf_chunks.pkl"
        def _sig(p):
            try:
                st = p.stat(); return f"{st.st_mtime_ns}|{st.st_size}"
            except OSError:
                return "none"
        def _fingerprint():
            # i109: stat-based fingerprint. The old one needed the unpickled
            # 159 MB pdf_chunks cache just to decide the SQLite index was
            # current, so every restart paid the unpickle + a full rebuild
            # check in a background thread that starved the UI of GIL.
            return f"v2|{_sig(src)}|{_sig(pdf_cache)}|{len(rec_docs)}"  # plain: parseable for overlay check
        idx = None
        if not with_pdfs:  # fast path: persisted index current -> never touch the pickle
            idx = SqliteBM25.open(self.db_path, "papers", _fingerprint())
            if idx is not None:
                with self.lock:
                    self.papers, self.records = idx, recs
                return len(recs), max(0, len(idx) - len(rec_docs))
            import sqlite3 as _sq
            try:
                _con = _sq.connect(f"file:{self.db_path}?mode=ro", uri=True)
                _row = _con.execute("SELECT fingerprint FROM meta WHERE name='papers'").fetchone()
                _con.close()
            except Exception:
                _row = None
            if _row and _row[0].split("|")[3:5] == _fingerprint().split("|")[3:5]:  # same PDF-cache signature
                base = SqliteBM25.open(self.db_path, "papers", _row[0])
                if base is not None:
                    idx = OverlayBM25(base, rec_docs, set(recs))
                    with self.lock:
                        self.papers, self.records = idx, recs
                    return len(recs), max(0, len(base) - int(_row[0].split("|")[5]))
        cache = pickle.loads(pdf_cache.read_bytes()) if pdf_cache.exists() else {}
        if with_pdfs:
            pdfs = [(rid, r["library_pdf"]) for rid, r in recs.items() if r.get("library_pdf") and Path(r["library_pdf"]).exists()]
            for n, (rid, p) in enumerate(pdfs):
                key = f"{p}|{os.path.getmtime(p)}|v2pages"  # i039: page-tagged chunks
                if key not in cache:
                    cache[key] = (rid, pdf_chunks(p))
                if progress and n % 20 == 0:
                    progress(f"reading PDFs {n}/{len(pdfs)}")
            pdf_cache.write_bytes(pickle.dumps(cache))
        fingerprint = _fingerprint()
        idx = BM25.load_sqlite(self.db_path, "papers", fingerprint)
        n_chunks = sum(len(c) for _, c in cache.values())
        if idx is None:
            idx = BM25()
            for d in rec_docs:
                idx.add(d)
            for key, (rid, chunks) in cache.items():
                if rid in private or rid not in recs:
                    continue
                title = (recs.get(rid) or {}).get("title") or rid
                for j, c in enumerate(chunks):
                    if isinstance(c, dict) and c.get("page"):  # i039 page citation
                        source = f"PDF p. {c['page']}"
                        if c.get("partial"):
                            source += f" ({partial_note(c['pages_total'])})"
                        idx.add({"id": rid, "title": title, "source": source, "text": c["text"],
                                 "page": c["page"], "pages_total": c.get("pages_total"),
                                 "partial": bool(c.get("partial"))})
                    else:  # pre-i039 cache entry: honest label until re-indexed
                        text = c["text"] if isinstance(c, dict) else c
                        idx.add({"id": rid, "title": title, "text": text,
                                 "source": f"PDF part {j + 1}/{len(chunks)} (page unknown; re-index PDFs for page numbers)"})
            try:
                idx.save_sqlite(self.db_path, "papers", fingerprint)
            except Exception:
                pass  # persistence is an optimisation; search still works
        with self.lock:
            self.papers, self.records = idx, recs
        return len(recs), n_chunks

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
        cache_p = INDEX_DIR / "file_chunks.pkl"
        entries = []  # (path, cache key, ext): walk+stat only, no file reads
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
                    entries.append((p, f"{p}|{st.st_mtime}|v2pages", ext))
        fingerprint = hashlib.sha256(
            ("|".join(sorted(k for _, k, _ in entries)) + f"|{len(entries)}").encode()).hexdigest()
        idx = SqliteBM25.open(self.db_path, "files", fingerprint)  # i109 hit: query in place, no load
        if idx is not None:
            with self.lock:
                self.files = idx
            return len(entries)
        cache = pickle.loads(cache_p.read_bytes()) if cache_p.exists() else {}
        new_cache, docs = {}, []
        for n, (p, key, ext) in enumerate(entries):
            if key in cache:
                chunks = cache[key]
            elif ext == ".pdf":  # i039: page-tagged chunks + partial warning
                chunks = pdf_chunks(p)
            else:
                chunks = chunk(p.read_text(encoding="utf-8", errors="replace"))
            new_cache[key] = chunks
            for j, c in enumerate(chunks):
                if isinstance(c, dict) and c.get("page"):
                    source = f"PDF p. {c['page']}"
                    if c.get("partial"):
                        source += f" ({partial_note(c['pages_total'])})"
                    docs.append({"id": str(p), "title": p.name, "source": source, "text": c["text"],
                                 "page": c["page"], "pages_total": c.get("pages_total"),
                                 "partial": bool(c.get("partial"))})
                else:
                    text = c["text"] if isinstance(c, dict) else c
                    docs.append({"id": str(p), "title": p.name, "text": text,
                                 "source": f"part {j + 1}/{len(chunks)}"})
            if progress and n % 200 == 0:
                progress(f"indexing files: {n}")
        cache_p.write_bytes(pickle.dumps(new_cache))
        idx = BM25()
        for d in docs:
            idx.add(d)
        try:
            idx.save_sqlite(self.db_path, "files", fingerprint)
        except Exception:
            pass
        with self.lock:
            self.files = idx
        return len(entries)

    def allowed(self, path):
        p = str(Path(path).resolve()).lower()
        roots = [f.lower() for f in self.folders] + [str((LIBRARY / "pdfs").resolve()).lower()]
        roots.append(str(Path(__file__).resolve().parent).lower())  # the app's own folder: it may read and edit itself
        return any(p == r or p.startswith(r.rstrip("\\/") + os.sep) for r in roots)


def coverage(hits, query):
    """Share of the query's terms found in the hits (0..1); low means the retrieval probably missed."""
    qt = set(tokens(query))
    if not qt or not hits:
        return 0.0
    got = set()
    for h in hits:
        got |= qt & set(tokens(h["title"] + " " + h["text"]))
    return len(got) / len(qt)


def edge_order(hits):
    """Lost in the Middle (Liu et al., TACL 2024): models use the start and end of the context best, so put the
    best hits there and the weakest in the middle. Input best-first; output 1st, 3rd, 5th ... 6th, 4th, 2nd."""
    return hits[::2] + hits[1::2][::-1]


def fmt_hits(hits, width=700, query=None):
    if not hits:
        hint = ""
        if query and CJK.search(query) and not TOKEN.search(query.lower()):
            hint = " The library is mostly English: search again with English keywords."
        return "No matches." + hint
    out = []
    if query:  # Corrective RAG / Chain-of-Note: say when the evidence is weak instead of letting the model lean on it
        cov = coverage(hits, query)
        if cov < 0.5:
            out.append(f"[Low match: these results contain only {int(cov * 100)}% of the query's terms. They may not answer "
                       "the question: reword the search (synonyms, English keywords) or say the sources do not cover it.]")
    for h in hits:
        t = re.sub(r"\s+", " ", h["text"])[:width]
        pdf_line = f"\npdf: {h['pdf']}" if h.get("pdf") else ""
        cite = f" [cite: p. {h['page']}]" if h.get("page") else ""  # i039
        warn = ""
        if h.get("partial") and "partly indexed" not in h["source"]:
            warn = f"\n[{partial_note(h.get('pages_total') or 0)}]"
        out.append(f"[{h['id']}] {h['title']} ({h['source']}, score {h['score']}){cite}{pdf_line}{warn}\n{t}")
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
