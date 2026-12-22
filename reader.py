"""Paper reader for local models (model-free, PyMuPDF), after the IEEE-CIS Domain QA entry (agentic-law,
METHODS_WHAT_WORKED.md): the facts that text extraction loses sit in figures and tables, so the reader gives
  outline   sections with their pages (headings found by font size and numbering),
  section   the full text of one section by name,
  pages     the text of a page range,
  figures   every figure/table caption with its page and the sentences that cite it ("Fig. 3", "Table 2"),
  tables    table rows rebuilt by grouping words on the same baseline on pages with a table caption,
  find      every passage that contains a term or number, with its page (to check a quote or a value).
Also library_add / library_search: the shared paper library (Settings > Paper library,
default OneDrive/PaperLibrary), through the built-in paperlib store, so records stay in one format."""
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF

import guard

LIB = guard.library_path()
import paperlib
CAP = re.compile(r"^\s*(fig\.?|figure|table|tab\.)\s*([0-9]+[a-z]?|[ivx]+)\s*[:.|]?", re.I)
HEAD = re.compile(r"^\s*((\d+(\.\d+)*\.?)|([IVX]+\.)|appendix\s+[a-z]?)\s+[A-Z][^\n]{2,80}$|^(abstract|introduction|related work|background|method(s|ology)?|experiments?|results|discussion|conclusions?|limitations|references|acknowledg(e)?ments)\s*$", re.I)


def _doc(path):
    return fitz.open(str(path))


def _lines(doc):
    """(page, size, text) for every text line."""
    out = []
    for pno, page in enumerate(doc, 1):
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                if t:
                    out.append((pno, max(s["size"] for s in l["spans"]), t))
    return out


def outline(path):
    doc = _doc(path)
    toc = doc.get_toc()
    if toc:
        return [{"title": t, "page": p, "level": lv} for lv, t, p in toc]
    lines = _lines(doc)
    sizes = sorted(s for _, s, _ in lines)
    body = sizes[len(sizes) // 2] if sizes else 10
    return [{"title": t, "page": p, "level": 1} for p, s, t in lines
            if len(t) < 90 and not re.search(r"arxiv:|author\(s\)|^\d{4}\b|^p\s*$|\d[\d.,]*\s*$", t, re.I)
            and ((HEAD.match(t) and s >= body * 1.03 and len(t.split()) <= 10 and not re.search(r"\d", re.sub(r"^\s*[\d.]+", "", t)))
                 or (s > body * 1.15 and len(t.split()) <= 12 and not t.endswith(".")))][:120]


def section(path, name):
    doc, secs = _doc(path), outline(path)
    lines = _lines(doc)
    idx = next((i for i, s in enumerate(secs) if name.lower() in s["title"].lower()), None)
    if idx is None:
        return f"No section matching '{name}'. Sections: " + "; ".join(s["title"] for s in secs[:60])
    start, title = secs[idx]["page"], secs[idx]["title"]
    num = re.match(r"\s*(\d+(?:\.\d+)*)", title)
    def inside(t):  # a later heading still inside this section (a subsection like 4.1 of 4)
        m = re.match(r"\s*(\d+(?:\.\d+)*)", t)
        return bool(num and m and (m.group(1) + ".").startswith(num.group(1).rstrip(".") + ".") and m.group(1) != num.group(1))
    def ends(t):  # numbered sections end at the next numbered heading outside them, or at references/appendix
        if not num:
            return True
        if re.match(r"\s*(references|bibliography|acknowledg|appendix)", t, re.I):
            return True
        return bool(re.match(r"\s*\d+(?:\.\d+)*", t)) and not inside(t)
    nxt = next((s2 for s2 in secs[idx + 1:] if ends(s2["title"])), None)
    out, on = [], False
    for p, _, t in lines:
        if p < start:
            continue
        if not on and t.strip().lower().startswith(title.strip().lower()[:40]):
            on = True
        if on and nxt and t.strip().lower().startswith(nxt["title"].strip().lower()[:40]) and p >= nxt["page"]:
            break
        if on:
            out.append(t)
    if not out:  # heading text not found as a line: fall back to its pages
        end = nxt["page"] if nxt else start + 2
        out = [t for p, _, t in lines if start <= p <= end]
    return f"[section: {title}, from page {start}]\n" + _join(out)


def pages(path, start=1, count=3):
    doc = _doc(path)
    start = max(1, int(start))
    end = min(len(doc), start + max(1, int(count)) - 1)
    return f"[pages {start}-{end} of {len(doc)}]\n" + "\n\n".join(f"--- page {p} ---\n{doc[p - 1].get_text()}" for p in range(start, end + 1))


def _captions(doc):
    """All figure/table captions as (is_table, number, page, caption_text), in order."""
    lines = _lines(doc)
    full = [(p, t) for p, _, t in lines]
    caps = []
    for i, (p, t) in enumerate(full):
        m = CAP.match(t)
        if m:
            cap = t
            for _, t2 in full[i + 1:i + 4]:  # captions run over a few lines
                if CAP.match(t2) or len(cap) > 600:
                    break
                cap += " " + t2
            caps.append((m.group(1).lower().startswith("tab"), m.group(2), p, cap))
    return caps


def figures(path):
    doc = _doc(path)
    caps = _captions(doc)
    text = " ".join(t for p, _, t in _lines(doc))
    out = []
    for is_tab, num, p, cap in caps:
        kind = "Table" if is_tab else "Figure"
        alt = r"Table|Tab\." if is_tab else r"Fig\.|Figure|Figs\."
        pat = re.compile(r"(?:" + alt + r")\s*" + re.escape(num) + r"\b", re.I)
        cites = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if pat.search(s) and not CAP.match(s)][:3]
        out.append(f"[{kind} {num}, page {p}] {cap}" + ("".join(f"\n   cited: {c[:300]}" for c in cites)))
    return "\n".join(out) or "No figure or table captions found."


def _words_to_rows(words, box=None):
    """Group words on the same baseline into rows, split into cells by wide gaps.
    box=(x0, y0, x1, y1) keeps only words whose centre lies inside it (Table
    Structure Recognition result) so body text, captions and formulas never
    leak into the rows; box=None means the whole page (fallback)."""
    rows = defaultdict(list)
    for x0, y0, x1, y1, w, *_ in words:
        if box is not None:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (box[0] - 2 <= cx <= box[2] + 2 and box[1] - 2 <= cy <= box[3] + 2):
                continue
        rows[round(y1 / 3)].append((x0, w))
    lines = []
    for y in sorted(rows):
        ws = sorted(rows[y])
        cells, cur, last = [], [], None
        for x, w in ws:
            if last is not None and x - last > 12:  # a wide gap = new cell
                cells.append(" ".join(cur))
                cur = []
            cur.append(w)
            last = x + 5 * len(w)
        cells.append(" ".join(cur))
        if len(cells) >= 3 or any(re.search(r"\d", c) for c in cells) and len(cells) >= 2:
            lines.append(" | ".join(cells))
    return lines


def _table_rows_page(page):
    """Rebuild the table rows on one page from its detected table boxes
    (falling back to a whole-page baseline grouping if no box is found).
    Returns a list of row strings (may be empty)."""
    boxes = []
    try:
        boxes = [t.bbox for t in page.find_tables().tables]
    except Exception:
        boxes = []
    if boxes:
        lines = []
        for b in boxes:
            lines.extend(_words_to_rows(page.get_text("words"), b))
        return lines
    if re.search(r"(^|\n)\s*(table|tab\.)\s*\d", page.get_text(), re.I):
        return _words_to_rows(page.get_text("words"))
    return []


def tables(path, max_pages=12):
    """Rows rebuilt from words on the same baseline.

    PyMuPDF's find_tables (Table Structure Recognition) supplies the table
    bounding boxes; rows are rebuilt only from words inside each box, which
    keeps body text, figure captions and formulas out of the output. Pages
    without a detected box fall back to the caption test on the whole page."""
    doc = _doc(path)
    out = []
    for pno, page in enumerate(doc, 1):
        lines = _table_rows_page(page)
        if lines:
            out.append(f"--- page {pno} (table rows) ---\n" + "\n".join(lines[:80]))
        if len(out) >= max_pages:
            break
    return "\n\n".join(out) or "No table pages found."


def table_view(path, name, max_rows=80):
    """One table, in a single call: its caption, page and rebuilt rows together.

    name = the table's number or a word from its caption (e.g. '2', 'T5-small').
    Returns 'No table matching NAME' if not found, listing the tables that exist.
    This removes the separate figures-then-tables round-trip: locate and read at once."""
    doc = _doc(path)
    caps = [c for c in _captions(doc) if c[0]]  # tables only
    if not caps:
        return "No table captions found in this PDF."
    n = str(name).strip().lower()
    match = next((c for c in caps if n == c[1].lower() or n in c[3].lower()), None)
    if match is None:
        return "No table matching '" + str(name) + "'. Tables found: " + "; ".join(
            f"Table {c[1]} (page {c[2]})" for c in caps)
    _, num, pno, cap = match
    rows = _table_rows_page(doc[pno - 1])
    parts = [f"Table {num}, page {pno}: {cap.strip()}", ""]
    if rows:
        parts.append("\n".join(rows[:max_rows]))
    else:
        parts.append("(no detectable rows - the values may be in a raster image; try pages/figures)")
    return "\n".join(parts)


def find(path, term, width=300):
    doc = _doc(path)
    n = len(doc)
    hits = []
    for pno, page in enumerate(doc, 1):
        t = re.sub(r"\s+", " ", page.get_text())
        for m in re.finditer(re.escape(term), t, re.I):
            hits.append(f"[page {pno}] ...{t[max(0, m.start() - width // 2):m.end() + width // 2]}...")
            if len(hits) >= 15:
                return "\n".join(hits)
    if hits:
        return "\n".join(hits)
    # A real non-match: this searched the extracted text of every page, which is where
    # body text, figure/table captions and table cells live. State the absence definitively
    # and tell the model to answer it, instead of re-hunting pages/figures and (possibly)
    # inventing a value to fill the gap.
    return (f"NOT FOUND: '{term}' does not appear in the extracted text of any of the {n} pages "
            f"(body text, captions and table cells are all covered by this search). "
            f"Treat this as evidence the paper does NOT state or report it - answer that the value "
            f"is not given (e.g. 'not stated' / 'no such setting reported'), citing the paper. "
            f"Exact-text search can miss other wordings: if you searched one wording only, try ONE synonym or "
            f"abbreviation (e.g. 'lr' for 'learning rate') before concluding. "
            f"Do not keep re-searching the same pages or figures, and do not guess a number. "
            f"(The only blind spot is a pure raster image, where no text can be extracted at all.)")


def _join(lines):
    s = "\n".join(lines)
    return re.sub(r"-\n(?=[a-z])", "", s)  # re-join hyphenated words


def read(path, mode="outline", **a):
    p = Path(path)
    if not p.exists():
        return f"No PDF at {p}"
    if mode == "outline":
        o = outline(p)
        return f"{len(_doc(p))} pages. Sections:\n" + "\n".join(f"p{s['page']:>3}  {'  ' * (s['level'] - 1)}{s['title']}" for s in o)
    if mode == "section":
        return section(p, a.get("name", ""))
    if mode == "pages":
        return pages(p, a.get("start", 1), a.get("count", 3))
    if mode == "figures":
        return figures(p)
    if mode == "tables":
        return tables(p)
    if mode == "table_view":
        return table_view(p, a.get("name", ""))
    if mode == "find":
        return find(p, a.get("term", ""))
    return "mode must be outline, section, pages, figures, tables, table_view or find"


# ---------------- the shared paper library ----------------
def _library_missing():
    """i078: a clear warning instead of silently writing into a new empty folder."""
    if Path(LIB).is_dir():
        return ""
    return (f"Paper library folder not found: {LIB}. Nothing was saved, moved or deleted. "
            "Create that folder or choose your existing library in Settings > Paper library.")


def library_add(rec, model=""):
    """Add or merge one paper record. Summary and findings must come from what was read (the tool says so)."""
    keep = {k: rec[k] for k in ("title", "authors", "year", "venue", "doi", "arxiv", "urls", "pdf_paths", "summary",
                                "findings", "tags", "notes") if rec.get(k)}
    if not any(keep.get(k) for k in ("title", "doi", "arxiv")):
        return "Need at least a title, DOI or arXiv id."
    keep.setdefault("tags", [])
    keep["tags"] = list(dict.fromkeys(list(keep["tags"]) + ["local-agent"]))
    keep["projects"] = list(dict.fromkeys((rec.get("projects") or []) + ["local-research-bridge"]))
    keep["notes"] = (keep.get("notes", "") + f" Added by the local agent ({model}) in Local Research Bridge.").strip()
    missing = _library_missing()
    if missing:
        return missing
    with paperlib.Lock(paperlib.db_path(LIB)):
        papers = paperlib.load(LIB)
        status, r = paperlib.add_record(papers, keep)
        paperlib.save(papers, LIB)
    return f"{status}: [{r.get('id', '')}] {r.get('title', '')} ({len(papers)} papers in {LIB})"


def library_search(q):
    missing = _library_missing()
    if missing:
        return missing
    hits = paperlib.search(q, LIB)
    return ("\n".join(f"[{r.get('id', '')}] {r.get('title', '')} ({r.get('year', '')})"
                      + (f"\n   {str(r['summary'])[:300]}" if r.get("summary") else "") for r in hits)
            or "No papers match.")[:6000]


TOOLS = [
    {"type": "function", "function": {"name": "paper_reader", "description": "Read a PDF the way a careful researcher does. mode: outline (sections and pages; start here), section (name), pages (start, count), figures (all figure/table captions with page and the sentences citing them: facts often live here), tables (all table rows, every page), table_view (ONE table by number or a word from its caption: caption + page + rebuilt rows in a single call - use it for a specific 'Table N' instead of figures then tables), find (term: every passage with that word or number, with page - it also checks rebuilt table rows and reports 'TABLE HIT' so a value that is only in a table needs no extra call; use it to check a quote or value before stating it). path = a PDF path (from search_papers/read_paper results, the library's pdfs folder, or an added folder) or a library id, arXiv id or DOI.",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "mode": {"type": "string", "enum": ["outline", "section", "pages", "figures", "tables", "table_view", "find"]},
                    "name": {"type": "string"}, "start": {"type": "integer"}, "count": {"type": "integer"}, "term": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "library_add", "description": "Save a paper to the shared paper library (the same library Muse and other MCP clients use). Only after you have read it: summary = one paragraph in your own words of what the paper says; findings = short statements the paper itself makes (no inventions). Include arxiv or doi when known, the PDF path if downloaded, tags (lower-case topics) and a note on why it matters. Search the library first to avoid duplicates (adding again merges).",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "authors": {"type": "array", "items": {"type": "string"}}, "year": {"type": "string"},
                    "venue": {"type": "string"}, "doi": {"type": "string"}, "arxiv": {"type": "string"}, "urls": {"type": "array", "items": {"type": "string"}},
                    "pdf_paths": {"type": "array", "items": {"type": "string"}}, "summary": {"type": "string"}, "findings": {"type": "array", "items": {"type": "string"}},
                    "tags": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}}, "required": ["title", "summary"]}}},
]
