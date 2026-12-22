"""Deterministic, CPU-only knowledge-tree growth (i033).

Daily bridge timer rotates targeted topics, searches arXiv, deduplicates against
the paper library, downloads a capped number of open-access PDFs, appends
library records, and adds provenance-bearing paper/topic nodes to kg.sqlite3.
No model/GPU is used. Private library/tree data stays under data/ + library.
"""
import hashlib
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import guard
import kg

HERE = Path(__file__).resolve().parent
STATE = HERE / "data" / "knowledge_growth.json"
LOG = HERE / "data" / "knowledge_growth_log.jsonl"
UA = {"User-Agent": "LocalResearchBridge/1.0 (knowledge growth)"}
TOPICS = [
    {"key": "african-languages", "query": "African languages large language model benchmark evaluation",
     "tags": ["african-languages", "benchmark"], "parent": "African languages NLP"},
    {"key": "code-mixed-safety", "query": "code-mixed multilingual safety guardrail language model",
     "tags": ["prompt-safety", "code-switching", "multilingual"], "parent": "Code-mixed prompt safety"},
    {"key": "transliteration", "query": "transliteration romanization multilingual language model",
     "tags": ["transliteration", "romanization", "multilingual"], "parent": "Transliteration and romanization"},
    {"key": "llm-attribution", "query": "LLM authorship attribution fingerprinting classification",
     "tags": ["llm-attribution"], "parent": "AI-text forensics"},
    {"key": "reader-training", "query": "LoRA contrastive classification encoder fine-tuning authorship",
     "tags": ["reader-training"], "parent": "AI-text forensics"},
    {"key": "rag-evaluation", "query": "retrieval augmented generation evaluation provenance reranking",
     "tags": ["rag", "evaluation", "provenance"], "parent": "Retrieval and evidence QA"},
    {"key": "agent-evaluation", "query": "LLM agent evaluation benchmark safety tool use",
     "tags": ["agents", "evaluation", "safety"], "parent": "Agentic systems"},
    {"key": "african-safety", "query": "African languages safety alignment refusal benchmark",
     "tags": ["african-languages", "prompt-safety"], "parent": "African languages NLP"},
]


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _load_state(path=STATE):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"topic_index": 0, "runs": 0, "papers_added": 0, "last_run": "", "last_topic": ""}


def _save_state(state, path=STATE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(state, indent=1), encoding="utf-8")


def goal_busy(goals_dir=None):
    goals_dir = Path(goals_dir or HERE / "data" / "goals")
    for f in goals_dir.glob("*/goal.json"):
        try:
            if json.loads(f.read_text(encoding="utf-8")).get("status") in ("running", "waiting_job"):
                return True
        except (OSError, ValueError):
            continue
    return False


def _get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def arxiv_search(query, k=25):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": "all:" + query, "start": 0, "max_results": k, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    out = []
    for e in ET.fromstring(_get(url)).findall("a:entry", ns):
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1])
        out.append({
            "arxiv": aid, "title": " ".join(e.findtext("a:title", "", ns).split()),
            "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
            "year": e.findtext("a:published", "", ns)[:4],
            "summary": " ".join(e.findtext("a:summary", "", ns).split()),
            "venue": e.findtext("arxiv:journal_ref", "", ns) or "arXiv",
            "doi": e.findtext("arxiv:doi", "", ns) or "",
        })
    return out


def _title_key(title):
    return re.sub(r"\W+", " ", (title or "").lower()).strip()


def library_index(library):
    ids, titles = set(), set()
    f = Path(library) / "papers.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("arxiv"):
                ids.add(str(r["arxiv"]).lower())
            if r.get("title"):
                titles.add(_title_key(r["title"]))
    return ids, titles


def _kg_counts(db_path=None):
    old = kg.DB
    try:
        if db_path:
            kg.DB = Path(db_path)
        return kg.stats()
    finally:
        kg.DB = old


def add_paper_node(paper, topic, db_path=None, source="knowledge-growth"):
    old = kg.DB
    try:
        if db_path:
            kg.DB = Path(db_path)
        parent = kg.add_node(topic["parent"], "subfield", source=source)
        nid = kg.add_node(paper["title"], "paper",
                          notes=f"arXiv:{paper['arxiv']} ({paper.get('year','')}). {paper.get('summary','')[:500]}",
                          id="paper:arxiv-" + paper["arxiv"].replace(".", "-"), source=source)
        kg.add_edge(nid, parent, "belongs_to", f"arXiv:{paper['arxiv']}", source)
        for tag in topic.get("tags", []):
            tid = kg.add_node(tag, "concept", source=source)
            kg.add_edge(nid, tid, "tagged", f"arXiv:{paper['arxiv']}", source)
        return nid
    finally:
        kg.DB = old


def run_once(cap=10, library=None, db_path=None, state_path=STATE, log_path=LOG,
             force=False, search=None, download=True):
    """One capped rotation step. Returns a JSON-able summary; never uses a model."""
    cap = max(0, min(int(cap or 10), 10))
    library = Path(library or guard.library_path())
    state = _load_state(state_path)
    before = _kg_counts(db_path)
    if not force and goal_busy():
        result = {"status": "deferred_goal_busy", "added": 0, "kg_before": before, "kg_after": before,
                  "next_topic": TOPICS[state["topic_index"] % len(TOPICS)]["key"]}
        _append_log(result, log_path)
        return result
    topic = TOPICS[state["topic_index"] % len(TOPICS)]
    ids, titles = library_index(library)
    candidates = (search or arxiv_search)(topic["query"], 25)
    added, skipped = [], 0
    pdfs = library / "pdfs"
    pdfs.mkdir(parents=True, exist_ok=True)
    for p in candidates:
        if len(added) >= cap:
            break
        if p["arxiv"].lower() in ids or _title_key(p["title"]) in titles:
            skipped += 1
            continue
        dest = pdfs / f"arxiv_{p['arxiv'].replace('/', '_')}.pdf"
        sha, status = "", "metadata_only"
        if download and not dest.exists():
            try:
                data = _get(f"https://arxiv.org/pdf/{p['arxiv']}", timeout=120)
                if data.startswith(b"%PDF") and len(data) <= 40 * 2**20:
                    dest.write_bytes(data)
                    sha, status = hashlib.sha256(data).hexdigest(), "downloaded"
            except Exception:
                status = "failed"
        elif dest.exists():
            data = dest.read_bytes()
            sha, status = hashlib.sha256(data).hexdigest(), "downloaded"
        rec = {
            "added": _now(), "arxiv": p["arxiv"], "authors": p["authors"], "doi": p.get("doi", ""),
            "findings": [], "first_read": "", "id": f"arxiv:{p['arxiv']}", "last_read": "",
            "library_pdf": str(dest) if status == "downloaded" else "",
            "notes": f"Added {_now()[:10]} knowledge-growth job topic {topic['key']}. Summary is the arXiv abstract; not yet read in full.",
            "pdf_checked": _now()[:10], "pdf_paths": [], "pdf_sha256": sha,
            "pdf_source": f"https://arxiv.org/pdf/{p['arxiv']}", "pdf_status": status,
            "projects": ["local-research-bridge"], "sessions": [],
            "source": "knowledge-growth", "summary": p["summary"],
            "tags": ["local-agent", "knowledge-growth", topic["key"]] + topic["tags"],
            "times_added": 1, "title": p["title"], "urls": [f"https://arxiv.org/abs/{p['arxiv']}"],
            "venue": p.get("venue") or "arXiv", "year": p.get("year", ""),
        }
        with (library / "papers.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        add_paper_node(p, topic, db_path=db_path)
        ids.add(p["arxiv"].lower()); titles.add(_title_key(p["title"])); added.append(p["arxiv"])
    state.update({"topic_index": state["topic_index"] + 1, "runs": state.get("runs", 0) + 1,
                  "papers_added": state.get("papers_added", 0) + len(added),
                  "last_run": _now(), "last_topic": topic["key"]})
    _save_state(state, state_path)
    result = {"status": "done", "topic": topic["key"], "query": topic["query"], "added": len(added),
              "added_arxiv": added, "skipped_duplicates": skipped, "cap": cap,
              "kg_before": before, "kg_after": _kg_counts(db_path),
              "next_topic": TOPICS[state["topic_index"] % len(TOPICS)]["key"], "state": state}
    _append_log(result, log_path)
    return result


def _append_log(result, log_path=LOG):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": _now(), **result}, ensure_ascii=False) + "\n")


SEED_NODES = [
    ("African languages NLP", "field", "Benchmarks, models, corpora and safety for African languages."),
    ("AfroBench", "dataset", "arXiv:2311.07978. Benchmark of LLMs on African languages; in library, PDF downloaded."),
    ("IrokoBench", "dataset", "arXiv:2406.03368. African-language benchmark in the LLM era; in library."),
    ("AfriqueLLM", "method", "arXiv:2601.06395. Data mixing and architecture for continued pretraining for African languages."),
    ("AfriGuard", "dataset", "arXiv:2610.26474. Safety and robust refusal for African languages."),
    ("Code-mixed safety guard", "project", "S/U prompt guard for code-mixed or transliterated coding prompts in 10 languages."),
    ("Safety Score", "metric", "R_U + R_S - 100 (Youden's J); official scorer only."),
    ("Code-mixed prompt safety", "subfield", "Safety classification when a language is mixed with English terms."),
    ("Transliteration and romanization", "subfield", "English or local language written in another script; romanized views can cut tokens and change guard behaviour."),
    ("Verdict judge ensemble", "method", "Several fine-tuned guards voting; learned class-balanced logistic weights on held-out log-odds."),
    ("Gemma verdict guard", "method", "One-token S/U verdict classifier; prompt cleaning decodes ASCII codes and drops ASCII art."),
    ("Romanized test-time view", "method", "Averaging a romanized copy/view at test time."),
    ("Held-out selection rule", "claim", "Select on held-out train only; never tune on dev/devtest. Confirm pre-upload picks on full dev with paired bootstrap."),
    ("Retrieval and evidence QA", "field", "Hybrid retrieval, reranking, provenance, figure/table evidence and calibrated judging."),
    ("Agentic systems", "field", "Tool-using agents, search policies, prompt/harness optimisation and evaluation."),
    ("Domain QA agent", "project", "Agentic domain QA over papers: lean single-call RAG answering with verified figure notes."),
    ("Lean single-call RAG answering", "method", "Retrieve then one direct answer call beat multi-step tool-calling 57.14 vs 47.14 in Domain QA."),
    ("Verified figure notes", "method", "Figure evidence moved hidden score: v73 60.48; figure-only questions 0/4 to 4/4 in overnight search."),
    ("Extractive context compression", "method", "Repeated-sentence removal + reranker pruning cut context ~10.1k to ~7.0k tokens without accuracy loss in tests."),
    ("Premise check", "method", "Explicit false-premise note fixes questions whose premise is wrong."),
    ("Calibrated strict judging", "method", "Local lenient judge over-passed wrong answers; strict rubric/reference key points tracked hidden judge better."),
    ("GEPA prompt evolution", "method", "Reflective mutation + Pareto parent selection for harness prompts; every addition must win on held-out data."),
    ("Learned corpus search policy", "method", "Tiny RL policy chooses dense/BM25/grep/tag/coarse-to-fine/stop; reward gold-evidence rank minus step cost."),
]
SEED_EDGES = [
    ("AfroBench", "belongs_to", "African languages NLP", "arXiv:2311.07978"),
    ("IrokoBench", "belongs_to", "African languages NLP", "arXiv:2406.03368"),
    ("AfriqueLLM", "belongs_to", "African languages NLP", "arXiv:2601.06395"),
    ("AfriGuard", "belongs_to", "African languages NLP", "arXiv:2610.26474"),
    ("Code-mixed safety guard", "measures", "Safety Score", "project notes"),
    ("Code-mixed safety guard", "belongs_to", "Code-mixed prompt safety", "project notes"),
    ("Code-mixed prompt safety", "subfield_of", "African languages NLP", "project notes"),
    ("Transliteration and romanization", "subfield_of", "Code-mixed prompt safety", "project notes"),
    ("Verdict judge ensemble", "used_in", "Code-mixed safety guard", "project notes"),
    ("Gemma verdict guard", "used_in", "Code-mixed safety guard", "project notes"),
    ("Romanized test-time view", "used_in", "Code-mixed safety guard", "project notes"),
    ("Held-out selection rule", "governs", "Code-mixed safety guard", "project notes"),
    ("agentic-law-public", "belongs_to", "Retrieval and evidence QA", "domain QA notes"),
    ("agentic-law-public", "belongs_to", "Agentic systems", "domain QA notes"),
    ("Lean single-call RAG answering", "used_in", "agentic-law-public", "domain QA notes"),
    ("Verified figure notes", "used_in", "agentic-law-public", "domain QA notes"),
    ("Extractive context compression", "used_in", "agentic-law-public", "domain QA notes"),
    ("Premise check", "used_in", "agentic-law-public", "domain QA notes"),
    ("Calibrated strict judging", "used_in", "agentic-law-public", "domain QA notes"),
    ("GEPA prompt evolution", "used_in", "agentic-law-public", "domain QA notes"),
    ("Learned corpus search policy", "used_in", "agentic-law-public", "domain QA notes"),
]


NTL_SEED_NODES = [
    ("LLM authorship attribution", "project", "Which model wrote a passage; sibling confusion between models from one lab dominates errors."),
    ("Sibling discrimination", "subfield", "Within-lab model separation; 54% of errors within-lab. Hard negatives, angular margin, label-aware contrastive losses."),
    ("Likelihood features", "method", "Log-rank, curvature, Binoculars/Ghostbuster/Min-K style surrogate-LM features as stack inputs."),
    ("Calibration and stacking", "method", "Temperature scaling per member on OOF, diverse stacking, calibrated ensemble members; choose on CV/held-out only."),
    ("Pool data", "concept", "External pool passages per label; held-out-safe filtering; scale is a main lever beyond train-only members."),
]
NTL_SEED_EDGES = [
    ("LLM authorship attribution", "belongs_to", "AI-text forensics", "project"),
    ("Sibling discrimination", "subfield_of", "LLM authorship attribution", "error analysis 2026-12-21"),
    ("Likelihood features", "used_in", "LLM authorship attribution", "lit wave 2026-12-21"),
    ("Calibration and stacking", "used_in", "LLM authorship attribution", "lit wave 2026-12-21"),
    ("Pool data", "used_in", "LLM authorship attribution", "project docs"),
]

def seed_knowledge(db_path=None, source="knowledge-growth-seed"):
    old = kg.DB
    try:
        if db_path:
            kg.DB = Path(db_path)
        before = kg.stats()
        ids = {label: kg.add_node(label, typ, notes=notes, source=source) for label, typ, notes in SEED_NODES + NTL_SEED_NODES}
        ids.setdefault("AI-text forensics", kg.add_node("AI-text forensics", "field", source=source))
        ids.setdefault("agentic-law-public", kg.add_node("agentic-law-public", "project", source=source))
        for src, rel, dst, ev in SEED_EDGES + NTL_SEED_EDGES:
            if src in ids and dst in ids:  # a seed edge naming an unseeded node must not crash startup
                kg.add_edge(ids[src], ids[dst], rel, ev, source)
        return {"kg_before": before, "kg_after": kg.stats(), "seed_nodes": len(SEED_NODES), "seed_edges": len(SEED_EDGES)}
    finally:
        kg.DB = old


def bootstrap(library=None, db_path=None):
    """Idempotent startup seed: generic topic nodes + paper nodes for knowledge-growth library records.

    i109: skipped entirely when seeds + library file are unchanged since the
    last successful run (marker in data/), instead of re-seeding every node/
    edge and re-scanning papers.jsonl on every restart."""
    library = Path(library or guard.library_path())
    f0 = library / "papers.jsonl"
    try:
        sig = f"{f0.stat().st_mtime_ns}|{f0.stat().st_size}"
    except OSError:
        sig = "none"
    marker = HERE / "data" / "knowledge_bootstrap.json"
    fp = hashlib.sha256(repr((SEED_NODES, SEED_EDGES, NTL_SEED_NODES, NTL_SEED_EDGES, sig, str(db_path or ""))).encode()).hexdigest()
    try:
        if json.loads(marker.read_text(encoding="utf-8")).get("fingerprint") == fp:
            return {"skipped": True, "kg_after": _kg_counts(db_path)}
    except Exception:
        pass
    seeded = seed_knowledge(db_path=db_path)
    added = 0
    f = library / "papers.jsonl"
    if f.exists():
        for line in f.open(encoding="utf-8"):
            try: r = json.loads(line)
            except ValueError: continue
            if not str(r.get("source","")).startswith("knowledge-growth") or not r.get("arxiv"): continue
            topic = next((t for t in TOPICS if t["key"] in r.get("tags", [])), next(t for t in TOPICS if t["key"]=="llm-attribution"))
            add_paper_node({"arxiv": r["arxiv"], "title": r["title"], "year": r.get("year", ""), "summary": r.get("summary", "")}, topic, db_path=db_path)
            added += 1
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"fingerprint": fp, "at": _now()}), encoding="utf-8")
    except Exception:
        pass
    return {**seeded, "library_paper_nodes": added, "kg_after": _kg_counts(db_path)}


def status(state_path=STATE, db_path=None):
    return {"state": _load_state(state_path), "kg": _kg_counts(db_path),
            "topics": [t["key"] for t in TOPICS], "goal_busy": goal_busy()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true"); ap.add_argument("--seed", action="store_true")
    ap.add_argument("--cap", type=int, default=10); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print(json.dumps(seed_knowledge() if a.seed else run_once(cap=a.cap, force=a.force), indent=1))
