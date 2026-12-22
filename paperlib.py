"""The shared paper library store, built into the app (no external agent tool needed).

One record per line in <library>/papers.jsonl. Records keep every field they
already have: adding a paper that is already there merges into its record
(list fields are unioned, a longer summary/findings replaces a shorter one,
other fields only fill gaps), so no private data is lost by an update.
Saves are atomic (write a temp file, then replace) under a file lock, so the
app, its MCP server and the browser extension can share one library safely.

CLI:  python paperlib.py search WORDS...   |   python paperlib.py add --json @record.json
The library folder comes from PAPERLIB_DIR, else guard.library_path().
"""
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

LIST_FIELDS = ("authors", "urls", "pdf_paths", "findings", "tags", "projects", "sessions")


def library_dir(lib=None):
    if lib:
        return Path(lib)
    if os.environ.get("PAPERLIB_DIR"):
        return Path(os.environ["PAPERLIB_DIR"])
    import guard
    return guard.library_path()


def db_path(lib=None):
    return library_dir(lib) / "papers.jsonl"


class Lock:
    """Cross-process file lock next to papers.jsonl (Lock(db_path()) as before)."""

    def __init__(self, path, timeout=60):
        self.lockfile = Path(str(path) + ".lock")
        self.timeout, self.fd = timeout, None

    def __enter__(self):
        self.lockfile.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + self.timeout
        while True:
            try:
                self.fd = os.open(self.lockfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                try:  # a crashed holder must not lock the library for ever
                    if time.time() - self.lockfile.stat().st_mtime > 600:
                        self.lockfile.unlink()
                        continue
                except OSError:
                    pass
                if time.time() > deadline:
                    raise TimeoutError(f"paper library is locked: {self.lockfile}")
                time.sleep(0.1)

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            self.lockfile.unlink()
        except OSError:
            pass


def load(lib=None):
    f = db_path(lib)
    out = []
    if f.exists():
        for line in f.open(encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def save(papers, lib=None):
    f = db_path(lib)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in papers:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, f)


def norm_doi(doi):
    d = (doi or "").strip().lower()
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)
    return d.rstrip(".,;)")


def norm_arxiv(arx):
    a = (arx or "").strip().lower()
    a = re.sub(r"^(https?://arxiv\.org/(abs|pdf)/|arxiv:)", "", a)
    return re.sub(r"(v\d+|\.pdf)$", "", a)


def _title_key(title):
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def find(papers, rec):
    """Index of the record for rec (by DOI, arXiv id, id, then exact title), or None."""
    doi, arx = norm_doi(rec.get("doi")), norm_arxiv(rec.get("arxiv"))
    for i, r in enumerate(papers):
        if doi and norm_doi(r.get("doi")) == doi:
            return i
        if arx and norm_arxiv(r.get("arxiv")) == arx:
            return i
        if rec.get("id") and r.get("id") == rec["id"]:
            return i
    key = _title_key(rec.get("title"))
    if key:
        for i, r in enumerate(papers):
            if _title_key(r.get("title")) == key:
                return i
    return None


def _new_id(rec):
    if rec.get("arxiv"):
        return "arxiv:" + norm_arxiv(rec["arxiv"])
    if rec.get("doi"):
        return "doi:" + norm_doi(rec["doi"])
    slug = re.sub(r"[^a-z0-9]+", "-", _title_key(rec.get("title")))[:60].strip("-")
    return (slug or "paper") + "-" + hashlib.sha1(_title_key(rec.get("title")).encode()).hexdigest()[:8]


def add_record(papers, rec):
    """Add rec to papers (in place, merging with an existing record). -> (status, record)"""
    rec = dict(rec)
    rec["doi"], rec["arxiv"] = norm_doi(rec.get("doi")), norm_arxiv(rec.get("arxiv"))
    today = dt.date.today().isoformat()
    i = find(papers, rec)
    if i is None:
        rec.setdefault("id", _new_id(rec))
        rec.setdefault("added", dt.datetime.now().isoformat(timespec="seconds"))
        rec.setdefault("times_added", 1)
        for k in LIST_FIELDS:
            rec.setdefault(k, [])
        papers.append(rec)
        return "added", rec
    r = papers[i]
    for k, v in rec.items():
        if k in LIST_FIELDS:
            r[k] = list(dict.fromkeys(list(r.get(k) or []) + list(v or [])))
        elif k in ("summary", "abstract"):
            if len(str(v or "")) > len(str(r.get(k) or "")):
                r[k] = v
        elif k == "notes":
            if v and v not in str(r.get("notes") or ""):
                r["notes"] = (str(r.get("notes") or "") + " " + str(v)).strip()
        elif v and not r.get(k):
            r[k] = v
    r["times_added"] = int(r.get("times_added") or 1) + 1
    r["last_read"] = today
    return "updated", r


def search(q, lib=None, limit=20):
    words = [w.lower() for w in re.split(r"\s+", q or "") if w]
    hits = []
    for r in load(lib):
        hay = " ".join(str(r.get(k) or "") for k in ("title", "summary", "notes", "venue")).lower() \
            + " " + " ".join(r.get("tags") or []) + " " + " ".join(r.get("findings") or [])
        if all(w in hay for w in words):
            hits.append(r)
    return hits[:limit]


def pdf_name(rec):
    """A safe PDF filename for a record: first author + year + short title."""
    author = re.sub(r"[^A-Za-z]+", "", (rec.get("authors") or ["paper"])[0].split()[-1]) or "paper"
    slug = re.sub(r"[^a-z0-9]+", "-", _title_key(rec.get("title")))[:60].strip("-") or "paper"
    return f"{author}{rec.get('year') or ''}_{slug}.pdf"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["search"]:
        for r in search(" ".join(argv[1:])):
            print(f"[{r.get('id', '')}] {r.get('title', '')} ({r.get('year', '')})")
            if r.get("summary"):
                print("   " + str(r["summary"])[:300])
        return 0
    if argv[:1] == ["add"] and len(argv) >= 3 and argv[1] == "--json":
        raw = Path(argv[2][1:]).read_text(encoding="utf-8") if argv[2].startswith("@") else argv[2]
        with Lock(db_path()):
            papers = load()
            status, r = add_record(papers, json.loads(raw))
            save(papers)
        print(f"{status}: [{r.get('id', '')}] {r.get('title', '')}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
