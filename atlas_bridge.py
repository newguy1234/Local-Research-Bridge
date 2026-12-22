"""Paper Atlas inside the bridge: scholarly search (OpenAlex, arXiv, Semantic Scholar), local collections,
open-access PDF download into the paper library's PDF folder, quote-checked extraction with a local
Ollama model, and evidence graphs. Its database lives in ./data/paper_atlas."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("PAPER_ATLAS_DB", str(HERE / "data" / "paper_atlas" / "library.sqlite3"))

from paper_atlas import service  # noqa: E402
from paper_atlas.store import PaperStore  # noqa: E402

import rag  # noqa: E402

STORE = PaperStore()
# PDFs Paper Atlas downloads go into the paper library's PDF folder (subfolder 'atlas').
PDF_DIR = rag.LIBRARY / "pdfs" / "atlas"
if rag.LIBRARY.is_dir():  # i078: a missing library stays missing (and warned about), not recreated empty
    PDF_DIR.mkdir(parents=True, exist_ok=True)
STORE.set_setting("pdf_output_dir", str(PDF_DIR))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA


def short(p):
    return {k: p[k] for k in ("id", "title", "year", "venue", "citation_count", "open_access_url") if k in p} | \
           {"authors": ", ".join(p.get("authors", [])[:4])}


def search(query, limit=15, from_year=None, scope="cs_methods"):
    r = service.discover(query, limit=int(limit), from_year=from_year, scope=scope, store=STORE)
    return {"collection_id": r["collection_id"], "count": r["count"], "warnings": r["warnings"],
            "papers": [short(p) | {"abstract": (p.get("abstract") or "")[:600]} for p in r["papers"]]}


def collections():
    return STORE.list_collections(50)


def collection(cid):
    c = STORE.get_collection(cid) or {}
    return {"collection": c, "papers": [short(service.paper_summary(p)) for p in STORE.get_papers(cid, 200)]}


def download(paper_ids):
    return service.download_selected_open_pdfs(list(paper_ids), output_dir=PDF_DIR, store=STORE)


def extract(paper_ids, model):
    return service.extract_selected_many(list(paper_ids), model=model, base_url=OLLAMA, pdf_dir=PDF_DIR, store=STORE)


def ask(collection_id, question, model):
    return service.ask_collection(question, collection_id, model=model, base_url=OLLAMA, store=STORE)


def graph(collection_id, limit=40):
    return service.get_graph(collection_id, limit=int(limit), store=STORE)


def expand(collection_id, paper_id, limit=12):
    return service.expand_collection(paper_id, collection_id=collection_id, limit=int(limit), store=STORE)


TOOLS = [
    {"type": "function", "function": {"name": "atlas_search", "description": "Paper Atlas: search OpenAlex, arXiv and Semantic Scholar for papers (online) and save them as a collection. Returns a collection id and the papers.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}, "from_year": {"type": "integer"},
                    "scope": {"type": "string", "enum": ["cs_methods", "cs_applied"]}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "atlas_collections", "description": "Paper Atlas: list saved collections.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "atlas_collection", "description": "Paper Atlas: papers in one saved collection.",
     "parameters": {"type": "object", "properties": {"collection_id": {"type": "string"}}, "required": ["collection_id"]}}},
    {"type": "function", "function": {"name": "atlas_expand", "description": "Paper Atlas: add related papers (recommendations, citers) of one paper to a collection.",
     "parameters": {"type": "object", "properties": {"collection_id": {"type": "string"}, "paper_id": {"type": "string"}}, "required": ["collection_id", "paper_id"]}}},
    {"type": "function", "function": {"name": "atlas_download_pdfs", "description": "Paper Atlas: download provider-listed open-access PDFs of these papers into the paper library's PDF folder.",
     "parameters": {"type": "object", "properties": {"paper_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["paper_ids"]}}},
    {"type": "function", "function": {"name": "atlas_extract", "description": "Paper Atlas: extract methods and claims from papers with exact quotes checked against the PDF (slow, uses the local model).",
     "parameters": {"type": "object", "properties": {"paper_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["paper_ids"]}}},
    {"type": "function", "function": {"name": "atlas_ask", "description": "Paper Atlas: answer a question from one saved collection, with paper ids for each point.",
     "parameters": {"type": "object", "properties": {"collection_id": {"type": "string"}, "question": {"type": "string"}}, "required": ["collection_id", "question"]}}},
    {"type": "function", "function": {"name": "atlas_graph", "description": "Paper Atlas: evidence graph (papers, topics, methods, claims, citations) of a collection.",
     "parameters": {"type": "object", "properties": {"collection_id": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["collection_id"]}}},
]


def run(name, a, model):
    if name == "atlas_search":
        return search(a["query"], a.get("limit") or 15, a.get("from_year"), a.get("scope") or "cs_methods")
    if name == "atlas_collections":
        return collections()
    if name == "atlas_collection":
        return collection(a["collection_id"])
    if name == "atlas_expand":
        return expand(a["collection_id"], a["paper_id"])
    if name == "atlas_download_pdfs":
        return download(a["paper_ids"])
    if name == "atlas_extract":
        return extract(a["paper_ids"], model)
    if name == "atlas_ask":
        return ask(a["collection_id"], a["question"], model)
    if name == "atlas_graph":
        return graph(a["collection_id"], a.get("limit") or 40)
    raise KeyError(name)
