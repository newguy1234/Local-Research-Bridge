"""Paper discovery for the local agent, with guardrails.

discover_papers  search arXiv and OpenAlex (free, no key; only the search words are sent), mark what the shared
                 library already has.
fetch_pdf        download one open-access PDF into the shared library's pdfs folder (PaperLibrary/pdfs by default),
                 only from an allow-list of open sources, only real PDFs under 40 MB, never overwriting.
Limits per run (opts): at most MAX_FETCH downloads and MAX_ADDS library adds, so a looping agent cannot flood
the library. Nothing here writes anywhere else."""
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import guard

LIB = guard.library_path()
PDFS = LIB / "pdfs"
UA = {"User-Agent": "LocalResearchBridge/1.0 (paper discovery)"}
ALLOWED_PDF_HOSTS = ("arxiv.org", "export.arxiv.org", "aclanthology.org", "openreview.net", "www.ncbi.nlm.nih.gov",
                     "europepmc.org", "proceedings.mlr.press", "papers.nips.cc", "proceedings.neurips.cc", "jmlr.org")
MAX_FETCH, MAX_ADDS = 12, 25
_last_arxiv = [0.0]


def _get(url, timeout=40):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _library_index():
    ids = set()
    f = LIB / "papers.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for k in ("arxiv", "doi"):
                if r.get(k):
                    ids.add(r[k].lower())
            if r.get("title"):
                ids.add(re.sub(r"\W+", " ", r["title"].lower()).strip())
    return ids


def _arxiv(q, k, since):
    wait = 3.1 - (time.time() - _last_arxiv[0])  # arXiv asks for 3 s between calls
    if wait > 0:
        time.sleep(wait)
    _last_arxiv[0] = time.time()
    terms = " AND ".join(f"all:{w}" for w in re.findall(r"[\w-]+", q)[:8])
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": terms, "start": 0, "max_results": k * 2, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(_get(url)).findall("a:entry", ns):
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1])
        year = e.findtext("a:published", "", ns)[:4]
        if since and year and int(year) < since:
            continue
        out.append({"title": " ".join(e.findtext("a:title", "", ns).split()), "year": year, "arxiv": aid,
                    "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)][:6],
                    "abstract": " ".join(e.findtext("a:summary", "", ns).split())[:700],
                    "pdf_url": f"https://arxiv.org/pdf/{aid}", "source": "arXiv"})
    return out[:k]


def _openalex(q, k, since):
    params = {"search": q, "per-page": k, "select": "id,doi,title,publication_year,authorships,open_access,primary_location,abstract_inverted_index,ids,cited_by_count"}
    if since:
        params["filter"] = f"from_publication_date:{since}-01-01"
    data = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    out = []
    for w in data.get("results", []):
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((p, t) for t, ps in inv.items() for p in ps)
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        arx = ""
        m = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", doi, re.I)
        if m:
            arx = m.group(1)
        oa = (w.get("open_access") or {}).get("oa_url") or ""
        out.append({"title": w.get("title") or "", "year": str(w.get("publication_year") or ""), "doi": doi, "arxiv": arx,
                    "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:6]],
                    "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "",
                    "abstract": " ".join(t for _, t in words)[:700], "cited_by": w.get("cited_by_count", 0),
                    "pdf_url": (f"https://arxiv.org/pdf/{arx}" if arx else oa), "source": "OpenAlex"})
    return out


def discover(query, k=8, since=0, sources=("arxiv", "openalex")):
    k = max(1, min(int(k or 8), 15))
    since = int(since or 0)
    have = _library_index()
    seen, rows, errs = set(), [], []
    for src, fn in (("arxiv", _arxiv), ("openalex", _openalex)):
        if src not in sources:
            continue
        try:
            for r in fn(query, k, since):
                key = (r.get("arxiv") or r.get("doi") or re.sub(r"\W+", " ", r["title"].lower()).strip()).lower()
                if key in seen:
                    continue
                seen.add(key)
                tkey = re.sub(r"\W+", " ", r["title"].lower()).strip()
                r["in_library"] = key in have or tkey in have
                rows.append(r)
        except Exception as e:
            errs.append(f"{src}: {type(e).__name__} {e}"[:200])
    lines = []
    for i, r in enumerate(rows, 1):
        ident = f"arXiv {r['arxiv']}" if r.get("arxiv") else (f"doi {r['doi']}" if r.get("doi") else "no id")
        lines.append(f"{i}. {r['title']} ({r['year']}; {', '.join(r['authors'][:3])}{' et al.' if len(r['authors']) > 3 else ''}) "
                     f"[{ident}; {r['source']}{'; cited ' + str(r['cited_by']) if r.get('cited_by') else ''}]"
                     f"{'  ALREADY IN LIBRARY' if r['in_library'] else ''}\n   pdf: {r.get('pdf_url') or 'none open'}\n   {r['abstract'][:450]}")
    head = f"{len(rows)} results for '{query}'" + (f" since {since}" if since else "") + ". Abstracts are not the paper: fetch_pdf and paper_reader before you claim findings."
    return head + ("\n" + "\n".join(lines) if lines else "") + ("\nErrors: " + "; ".join(errs) if errs else "")


def fetch_pdf(a, counter):
    """a: arxiv or url. Returns the saved path or a refusal."""
    if counter.get("fetch", 0) >= MAX_FETCH:
        return f"Refused: this run already downloaded {MAX_FETCH} PDFs (limit). Read what you have."
    arx = (a.get("arxiv") or "").strip()
    url = (a.get("url") or "").strip()
    if arx:
        arx = re.sub(r"^(arxiv:)|v\d+$", "", arx, flags=re.I)
        if not re.fullmatch(r"\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7}", arx):
            return "Not a valid arXiv id."
        url, name = f"https://arxiv.org/pdf/{arx}", f"arxiv_{arx.replace('/', '_')}.pdf"
    elif url:
        host = urllib.parse.urlparse(url).hostname or ""
        if not any(host == h or host.endswith("." + h) for h in ALLOWED_PDF_HOSTS):
            return f"Refused: {host} is not an allowed open-access source ({', '.join(ALLOWED_PDF_HOSTS)})."
        name = "web_" + re.sub(r"[^\w.-]+", "_", urllib.parse.urlparse(url).path.strip("/"))[-80:]
        if not name.endswith(".pdf"):
            name += ".pdf"
    else:
        return "Give arxiv (an id) or url."
    if not LIB.is_dir():  # i078: never silently create a new empty library
        return f"Paper library folder not found: {LIB}. Nothing was saved, moved or deleted. Create that folder or choose your existing library in Settings > Paper library."
    PDFS.mkdir(parents=True, exist_ok=True)
    dest = PDFS / name
    if dest.exists():
        return f"Already in the library: {dest}"
    try:
        data = _get(url, timeout=120)
    except Exception as e:
        return f"Download failed: {type(e).__name__} {e}"[:300]
    if not data.startswith(b"%PDF"):
        return "Refused: the server did not return a PDF (maybe a landing page or a block). Do not work around it."
    if len(data) > 40 * 2 ** 20:
        return "Refused: PDF larger than 40 MB."
    dest.write_bytes(data)
    counter["fetch"] = counter.get("fetch", 0) + 1
    return f"Saved {len(data) // 1024} KB to {dest}. Next: paper_reader(path, mode=outline), then section/figures/find, then library_add with pdf_paths=[this path]."


TOOLS = [
    {"type": "function", "function": {"name": "discover_papers", "description": "Find papers on the web (arXiv + OpenAlex). Returns titles, ids, open PDF links, abstracts and whether the shared library already has each. Use several different queries for a topic. since = earliest year.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}, "since": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "fetch_pdf", "description": "Download one open-access PDF into the shared library's pdfs folder. Give arxiv (id like 2401.01234) or url (open sources only: arXiv, ACL Anthology, OpenReview, PMC, PMLR, NeurIPS, JMLR). At most 12 per run.",
     "parameters": {"type": "object", "properties": {"arxiv": {"type": "string"}, "url": {"type": "string"}}}}},
]
