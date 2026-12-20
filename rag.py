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
