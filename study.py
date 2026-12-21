"""Read a whole paper or web page and understand it: every page is read (coverage is reported, never assumed), in
chunks that fit the model's context, then merged into one digest. Quotes the model gives are kept only if they are
really in the text. The digest feeds the bullet-point view and the paper / website teacher.

Digest: title, tldr, bullets[{text, page}], problem, method, results[{claim, quote, page}], limitations[],
open_questions[], glossary[{term, meaning}], prerequisites[], coverage {pages_read, pages_total}.
Cached per source text and model in index/digests, so a paper is digested once."""
import hashlib
import html
import json
import re
import urllib.request
from pathlib import Path

import goal_recovery

HERE = Path(__file__).resolve().parent
CACHE = HERE / "index" / "digests"
UA = {"User-Agent": "Mozilla/5.0 (LocalResearchBridge study)"}
CHUNK_TOKENS = 3000


# ------------------------------------------------------------------ sources
def is_url(ref):
    return bool(re.match(r"https?://", str(ref or "").strip(), re.I))


def web_pages(url, timeout=40):
    """A web page as text 'pages' of about 3500 characters (no browser needed)."""
    raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read(6_000_000)
    text = raw.decode("utf-8", "replace")
    title = html.unescape((re.search(r"(?is)<title[^>]*>(.*?)</title>", text) or [None, url])[1]).strip()
    text = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|form)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<(br|/p|/div|/h\d|/li|/tr)[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = "\n".join(l.strip() for l in text.split("\n") if len(l.strip()) > 2)
    pages, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) > 3500 and cur:
            pages.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        pages.append(cur)
    return title[:200], pages


def pdf_pages(path):
    import fitz
    doc = fitz.open(str(path))
    meta = (doc.metadata or {}).get("title") or Path(path).stem
    return meta[:200], [p.get_text() for p in doc]


def load_source(ref, resolve_pdf=None):
    """(kind, title, pages[], where). ref: URL, PDF path, or a library/arXiv id that resolve_pdf turns into a path."""
    ref = str(ref or "").strip()
    if is_url(ref):
        if ref.lower().split("?")[0].endswith(".pdf") or "arxiv.org/pdf/" in ref:
            dest = CACHE / ("web_" + hashlib.sha1(ref.encode()).hexdigest()[:16] + ".pdf")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(urllib.request.urlopen(urllib.request.Request(ref, headers=UA), timeout=120).read(80_000_000))
            t, p = pdf_pages(dest)
            return "pdf", t, p, ref
        t, p = web_pages(ref)
        return "web", t, p, ref
    path = Path(ref) if ref.lower().endswith(".pdf") and Path(ref).exists() else Path(resolve_pdf(ref)) if resolve_pdf and resolve_pdf(ref) else None
    if path is None and re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", ref):  # an arXiv id with no local PDF: the open copy
        return load_source(f"https://arxiv.org/pdf/{ref}", resolve_pdf)
    if path is None or not path.exists():
        raise FileNotFoundError(f"No PDF or page for '{ref}': give a PDF path, a library id with a PDF, an arXiv id or a URL.")
    t, p = pdf_pages(path)
    return "pdf", t, p, str(path)


# ------------------------------------------------------------------ the model
def _ask(app, model, prompt, ctx=8192, max_tokens=1400):
    est = getattr(app, "text_tokens", lambda s: len(s) / 3.2)
    prompt = goal_recovery.fit_prompt(prompt, ctx - max_tokens - 300, est)
    req = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
           "think": "low" if str(model).partition(":")[0].lower() == "muse-glimmer-1.5" else False, "keep_alive": "2h", "options": {"num_ctx": ctx, "num_predict": max_tokens, "temperature": 0.1}}
    for attempt in range(2):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(app.OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                         {"Content-Type": "application/json"}), timeout=900).read())
            if hasattr(app, "note_usage"):
                app.note_usage(r, ctx)
            txt = r["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            return json.loads(m.group(0)) if m else {}
        except urllib.error.HTTPError as e:
            if attempt == 0 and "think" in e.read().decode("utf-8", "replace").lower():
                req.pop("think", None)
                continue
            raise
        except ValueError:
            if attempt == 0:
                continue
            return {}
    return {}


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def chunks(pages, est, budget=None):
    """Consecutive page groups under the token budget; a long page is split. Every page lands in a chunk."""
    budget = budget or CHUNK_TOKENS
    out, cur, pnos = [], "", []
    for i, p in enumerate(pages, 1):
        parts = [p[j:j + int(budget * 3)] for j in range(0, max(len(p), 1), int(budget * 3))] if est(p) > budget else [p]
        for part in parts:
            if cur and est(cur + part) > budget:
                out.append((pnos, cur))
                cur, pnos = "", []
            cur += f"\n--- page {i} ---\n{part}"
            if i not in pnos:
                pnos.append(i)
    if cur.strip():
        out.append((pnos, cur))
    return out


def digest(app, ref, model, emit=lambda e: None, resolve_pdf=None, lang=""):
    kind, title, pages, where = load_source(ref, resolve_pdf)
    est = getattr(app, "text_tokens", lambda s: len(s) / 3.2)
    key = hashlib.sha1(("\n".join(pages) + model + lang).encode("utf-8", "replace")).hexdigest()[:20]
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{key}.json"
    if cp.exists():
        d = json.loads(cp.read_text(encoding="utf-8"))
        emit({"type": "info", "text": f"digest from cache (read {d['coverage']['pages_read']} of {d['coverage']['pages_total']} pages)"})
        return d
    full = _norm("\n".join(pages))
    parts = chunks(pages, est)
    notes, read = [], set()
    for n, (pnos, text) in enumerate(parts, 1):
        emit({"type": "info", "text": f"reading part {n} of {len(parts)} (pages {pnos[0]}-{pnos[-1]} of {len(pages)})"})
        j = _ask(app, model, f"""You are reading part {n} of {len(parts)} of "{title}" ({'a research paper' if kind == 'pdf' else 'a web page'}).
Extract what THIS part says, nothing from memory. Quotes must be copied exactly from the text.
Return JSON: {{"points": [{{"text": "one key point in your own words", "page": number}}],
 "claims": [{{"claim": "a result or claim", "quote": "exact short quote that states it (with its number if any)", "page": number}}],
 "method": "what this part says about the method/approach, or empty",
 "problem": "what this part says about the problem/motivation, or empty",
 "limitations": ["limitations or caveats stated here"], "terms": [{{"term": "...", "meaning": "plain explanation"}}]}}

TEXT:
{text}""")
        read.update(pnos)
        claims = [c for c in (j.get("claims") or []) if isinstance(c, dict) and len(_norm(c.get("quote"))) >= 12 and _norm(c.get("quote")) in full]
        notes.append({"pages": pnos, "points": [p for p in (j.get("points") or []) if isinstance(p, dict) and p.get("text")][:8],
                      "claims": claims[:6], "method": str(j.get("method") or "")[:800], "problem": str(j.get("problem") or "")[:600],
                      "limitations": [str(x)[:300] for x in (j.get("limitations") or [])][:4],
                      "terms": [t for t in (j.get("terms") or []) if isinstance(t, dict) and t.get("term")][:6]})
    emit({"type": "info", "text": "putting it together"})
    lang_rule = {"yue": "Write every text field in written Cantonese (Traditional characters).",
                 "zh-Hant": "Write every text field in Chinese (Traditional characters).",
                 "zh-Hans": "Write every text field in Simplified Chinese."}.get(lang, "")
    j = _ask(app, model, f"""Merge these reading notes on "{title}" into one digest. Use only the notes. {lang_rule}
Return JSON: {{"tldr": "2 sentences", "bullets": [{{"text": "8-14 bullet points covering the whole source in order", "page": number}}],
 "problem": "...", "method": "...", "limitations": ["..."], "open_questions": ["what the source leaves open"],
 "prerequisites": ["concepts a reader should know first"], "glossary": [{{"term": "...", "meaning": "..."}}]}}

NOTES:
{json.dumps(notes, ensure_ascii=False)}""", ctx=16384, max_tokens=2500)
    d = {"title": title, "kind": kind, "source": where, "model": model,
         "tldr": str(j.get("tldr") or ""), "bullets": [b for b in (j.get("bullets") or []) if isinstance(b, dict) and b.get("text")][:16],
         "problem": str(j.get("problem") or ""), "method": str(j.get("method") or ""),
         "results": [c for n_ in notes for c in n_["claims"]][:20],
         "limitations": [str(x) for x in (j.get("limitations") or [])][:8] or [x for n_ in notes for x in n_["limitations"]][:8],
         "open_questions": [str(x) for x in (j.get("open_questions") or [])][:6], "prerequisites": [str(x) for x in (j.get("prerequisites") or [])][:6],
         "glossary": [g for g in (j.get("glossary") or []) if isinstance(g, dict) and g.get("term")][:15],
         "coverage": {"pages_read": len(read), "pages_total": len(pages), "parts": len(parts)}}
    if not d["bullets"]:  # the merge failed: fall back to the per-part points, so nothing read is lost
        d["bullets"] = [p for n_ in notes for p in n_["points"]][:16]
    cp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def bullets_md(d):
    cov = d["coverage"]
    out = [f"**{d['title']}** — read {cov['pages_read']} of {cov['pages_total']} {'pages' if d['kind'] == 'pdf' else 'sections'}"]
    if d.get("tldr"):
        out.append(f"\n{d['tldr']}\n")
    out += [f"- {b['text']}" + (f" (p{b['page']})" if b.get("page") and d["kind"] == "pdf" else "") for b in d["bullets"]]
    if d.get("results"):
        out.append("\n**Results, quoted from the text**")
        out += [f"- {c['claim']} — \"{c['quote']}\"" + (f" (p{c['page']})" if c.get("page") else "") for c in d["results"][:8]]
    if d.get("limitations"):
        out.append("\n**Limitations**")
        out += [f"- {x}" for x in d["limitations"]]
    return "\n".join(out)


def teacher_brief(d):
    """What the teacher works from (put in the chat as context)."""
    return (f"STUDY MATERIAL (digest of the whole {'paper' if d['kind'] == 'pdf' else 'web page'}, {d['coverage']['pages_read']} of "
            f"{d['coverage']['pages_total']} parts read):\n" + json.dumps({k: d[k] for k in ("title", "tldr", "problem", "method", "bullets", "results",
                                                                                         "limitations", "open_questions", "prerequisites", "glossary")},
                                                                       ensure_ascii=False)[:14000])


TOOLS = [
    {"type": "function", "function": {"name": "study_source", "description": "Read a WHOLE paper or web page (every page, in parts) and return its digest: tl;dr, bullet points with pages, problem, method, quoted results, limitations, open questions, prerequisites, glossary, and how many pages were read. ref = PDF path, library id, arXiv id or URL. Use it before teaching or summarising a source.",
     "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]}}},
]
