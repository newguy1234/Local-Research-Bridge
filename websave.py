"""Save papers from the browser (the Edge extension in edge_extension/) into the shared paper library.

The record and its PDF are written through the built-in paperlib store (add_record under its file
lock, PDF named by paperlib.pdf_name, library_pdf/pdf_sha256/pdf_source set), so Muse, the local
agents and the MCP clients all see the paper at once.

PDF bytes come from the browser when it can fetch them with your own access (the tab you are viewing). Otherwise the
app downloads the link itself. Never from shadow libraries; the file must really be a PDF (starts with %PDF), at most
60 MB; an existing file is never overwritten."""
import base64
import datetime as dt
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import guard

BLOCKED = ("sci-hub", "scihub", "libgen", "library.lol", "z-lib", "zlibrary", "z-library", "1lib.", "annas-archive",
           "singlelogin", "booksc.", "b-ok.", "libstc", "nexus")
MAX_BYTES = 60 * 2 ** 20
UA = {"User-Agent": "Mozilla/5.0 (compatible; local-research-bridge/1.0; personal reference library)"}


def _pl(lib):
    import paperlib
    return paperlib, paperlib  # pdf_name lives in paperlib now


def blocked(url):
    host = (urllib.parse.urlparse(url or "").hostname or "").lower()
    return any(b in host for b in BLOCKED)


def ids_from(url):
    """arXiv id and DOI found in a URL."""
    u = urllib.parse.unquote(url or "")
    arx = re.search(r"arxiv\.org/(?:abs|pdf|html)/([a-z\-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})", u, re.I)
    doi = re.search(r"(?:doi\.org/|/doi/(?:abs/|full/|pdf/|epdf/)?)(10\.\d{4,9}/[^\s?#&]+)", u, re.I)
    return (arx.group(1) if arx else ""), (re.sub(r"(\.pdf|/)$", "", doi.group(1), flags=re.I) if doi else "")


def _http(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def arxiv_meta(arx):
    """Title, authors, year, abstract from the arXiv API (one request)."""
    try:
        x = ET.fromstring(_http(f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arx)}", 30))
    except Exception:
        return {}
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = x.find("a:entry", ns)
    if e is None or e.find("a:title", ns) is None:
        return {}
    return {"title": " ".join(e.find("a:title", ns).text.split()),
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
            "year": (e.find("a:published", ns).text or "")[:4], "abstract": " ".join((e.find("a:summary", ns).text or "").split())}


def openalex_meta(doi):
    """Title, authors, year, venue and an open-access PDF link (if OpenAlex lists one) for a DOI."""
    try:
        w = json.loads(_http(f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi)}", 30))
    except Exception:
        return {}
    loc = w.get("best_oa_location") or {}
    return {"title": w.get("title") or "", "authors": [a["author"]["display_name"] for a in w.get("authorships", [])][:30],
            "year": str(w.get("publication_year") or ""), "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "",
            "oa_pdf": loc.get("pdf_url") or ""}


def check(meta, lib=None):
    """Is this paper in the library already? -> {in_library, id, title, has_pdf}"""
    lib = Path(lib or guard.LIBRARY)
    if not lib.is_dir():
        return {"in_library": False, "error": f"Paper library folder not found: {lib}. Nothing was saved, moved or deleted. Create that folder or choose your existing library in Settings > Paper library."}
    pl, _ = _pl(lib)
    arx, doi = ids_from(meta.get("url", ""))
    rec = {"title": meta.get("title", ""), "doi": pl.norm_doi(meta.get("doi") or doi), "arxiv": pl.norm_arxiv(meta.get("arxiv") or arx)}
    papers = pl.load(lib)
    i = pl.find(papers, rec)
    if i is None:
        return {"in_library": False, "arxiv": rec["arxiv"], "doi": rec["doi"]}
    r = papers[i]
    if guard.private_paper(r):
        return {"in_library": True, "id": "(private)", "title": "", "has_pdf": False}
    return {"in_library": True, "id": r["id"], "title": r.get("title", ""), "has_pdf": bool(r.get("library_pdf") and Path(r["library_pdf"]).exists()),
            "arxiv": rec["arxiv"], "doi": rec["doi"]}


def save(meta, lib=None):
    """meta: title, authors, year, venue, doi, arxiv, url, pdf_url, abstract, tags, project, notes, pdf_b64, want_pdf.
    Returns {ok, status, id, title, pdf, message}."""
    lib = Path(lib or guard.LIBRARY)
    if not lib.is_dir():
        return {"ok": False, "message": f"Paper library folder not found: {lib}. Nothing was saved, moved or deleted. Create that folder or choose your existing library in Settings > Paper library."}
    pl, pdl = _pl(lib)
    url, pdf_url = (meta.get("url") or "").strip(), (meta.get("pdf_url") or "").strip()
    for u in (url, pdf_url):
        if blocked(u):
            return {"ok": False, "message": "Refused: shadow libraries are not used for the paper library."}
    arx, doi = ids_from(url)
    arx2, doi2 = ids_from(pdf_url)
    arx = pl.norm_arxiv(meta.get("arxiv") or arx or arx2)
    doi = pl.norm_doi(meta.get("doi") or doi or doi2)
    info = {}
    if arx and not meta.get("title"):
        info = arxiv_meta(arx)
    elif doi and not meta.get("title"):
        info = openalex_meta(doi)
    title = (meta.get("title") or info.get("title") or "").strip()
    if not (title or doi or arx):
        return {"ok": False, "message": "Nothing to save: no title, DOI or arXiv id found on this page."}

    # the PDF: bytes from the browser, else download the link (or arXiv / an open-access copy)
    data, src, note = None, "", ""
    if meta.get("pdf_b64"):
        data, src = base64.b64decode(meta["pdf_b64"]), "browser: " + (pdf_url or url)
    elif meta.get("want_pdf", True):
        for cand in [pdf_url, f"https://arxiv.org/pdf/{arx}" if arx else "", info.get("oa_pdf", ""),
                     url if url.lower().split("?")[0].endswith(".pdf") else ""]:
            if not cand or blocked(cand):
                continue
            try:
                got = _http(cand, 120)
            except Exception as e:
                note = f"could not download {cand}: {type(e).__name__}"
                continue
            if got.startswith(b"%PDF"):
                data, src = got, cand
                break
            note = f"{cand} did not return a PDF (a landing page or a login): open the PDF in a tab and save from there"
    if data is not None and not data.startswith(b"%PDF"):
        data, note = None, "the browser's file is not a PDF"
    if data is not None and len(data) > MAX_BYTES:
        data, note = None, "the PDF is larger than 60 MB"

    today = dt.date.today().isoformat()
    tags = ["saved-from-edge"] + [t.strip().lower() for t in (meta.get("tags") or []) if t.strip()]
    rec = {"title": title, "authors": [a for a in (meta.get("authors") or info.get("authors") or []) if a][:40],
           "year": str(meta.get("year") or info.get("year") or ""), "venue": meta.get("venue") or info.get("venue") or "",
           "doi": doi, "arxiv": arx, "urls": [u for u in dict.fromkeys([url, pdf_url, f"https://doi.org/{doi}" if doi else ""]) if u],
           "pdf_paths": [], "summary": "", "findings": [], "tags": list(dict.fromkeys(tags)),
           "projects": [p for p in [meta.get("project", "").strip()] if p], "sessions": [],
           "notes": ((meta.get("notes") or "").strip() + f" Saved from Microsoft Edge by the user on {today}.").strip(),
           "source": "edge-extension"}
    abstract = (meta.get("abstract") or info.get("abstract") or "").strip()
    with pl.Lock(pl.db_path(lib)):
        papers = pl.load(lib)
        status, r = pl.add_record(papers, rec)
        if abstract and not r.get("abstract"):
            r["abstract"] = abstract[:5000]
        pdf_msg = ""
        have = r.get("library_pdf") and Path(r["library_pdf"]).exists()
        if data is not None and not have:
            pdir = lib / "pdfs"
            pdir.mkdir(parents=True, exist_ok=True)
            dest = pdir / pdl.pdf_name(r)
            sha = hashlib.sha256(data).hexdigest()
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                dest = dest.with_name(dest.stem + "_edge.pdf")
            if not dest.exists():
                dest.write_bytes(data)
            r.update({"library_pdf": str(dest), "pdf_sha256": sha, "pdf_source": src[:300], "pdf_status": "downloaded", "pdf_checked": today})
            pdf_msg = f"PDF saved ({len(data) // 1024} KB)"
        elif have:
            pdf_msg = "PDF already in the library"
        else:
            pdf_msg = "no PDF" + (f": {note}" if note else "")
        pl.save(papers, lib)
    return {"ok": True, "status": status, "id": r["id"], "title": r.get("title", ""), "pdf": r.get("library_pdf"),
            "message": f"{'Added' if status == 'added' else 'Already there, updated'}: {r.get('title') or r['id']} · {pdf_msg}"}
