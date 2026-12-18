"""Editable knowledge graph (SQLite in ./data/kg.sqlite3): nodes (paper, concept, method, dataset, person, project,
claim, ...) and labelled edges with evidence. Filled by the model (kg_* tools), by importing Paper Atlas
collection graphs, and by hand in the Graph tab."""
import re
import sqlite3
import threading
import time
from pathlib import Path

DB = Path(__file__).resolve().parent / "data" / "kg.sqlite3"
DB.parent.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()


def _con():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.executescript("""
      CREATE TABLE IF NOT EXISTS nodes (id TEXT PRIMARY KEY, label TEXT, type TEXT, notes TEXT DEFAULT '',
                                        source TEXT DEFAULT '', updated REAL);
      CREATE TABLE IF NOT EXISTS edges (id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT, dst TEXT, rel TEXT,
                                        evidence TEXT DEFAULT '', source TEXT DEFAULT '', updated REAL,
                                        UNIQUE(src, dst, rel));""")
    return c


def slug(label, type_="concept"):
    return f"{type_}:" + re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:80]


def add_node(label, type="concept", notes="", id=None, source="user"):
    nid = id or slug(label, type)
    with _lock, _con() as c:
        c.execute("""INSERT INTO nodes(id,label,type,notes,source,updated) VALUES(?,?,?,?,?,?)
                     ON CONFLICT(id) DO UPDATE SET label=excluded.label, type=excluded.type,
                     notes=CASE WHEN excluded.notes!='' THEN excluded.notes ELSE nodes.notes END, updated=excluded.updated""",
                  (nid, label, type, notes, source, time.time()))
    return nid


def add_edge(src, dst, rel, evidence="", source="user"):
    with _lock, _con() as c:
        for n in (src, dst):
            if not c.execute("SELECT 1 FROM nodes WHERE id=?", (n,)).fetchone():
                label = n.split(":", 1)[-1].replace("-", " ")
                c.execute("INSERT INTO nodes(id,label,type,source,updated) VALUES(?,?,?,?,?)",
                          (n, label, n.split(":", 1)[0] if ":" in n else "concept", source, time.time()))
        c.execute("""INSERT INTO edges(src,dst,rel,evidence,source,updated) VALUES(?,?,?,?,?,?)
                     ON CONFLICT(src,dst,rel) DO UPDATE SET evidence=excluded.evidence, updated=excluded.updated""",
                  (src, dst, rel, evidence, source, time.time()))


def update_node(id, **kw):
    keys = [k for k in ("label", "type", "notes") if k in kw]
    if keys:
        with _lock, _con() as c:
            c.execute(f"UPDATE nodes SET {', '.join(k + '=?' for k in keys)}, updated=? WHERE id=?",
                      [kw[k] for k in keys] + [time.time(), id])


def delete_node(id):
    with _lock, _con() as c:
        c.execute("DELETE FROM edges WHERE src=? OR dst=?", (id, id))
        c.execute("DELETE FROM nodes WHERE id=?", (id,))


def delete_edge(eid):
    with _lock, _con() as c:
        c.execute("DELETE FROM edges WHERE id=?", (int(eid),))


def find(q, limit=20):
    like = f"%{q.lower()}%"
    with _con() as c:
        return [dict(r) for r in c.execute("SELECT * FROM nodes WHERE lower(label) LIKE ? OR lower(id) LIKE ? OR lower(notes) LIKE ? LIMIT ?",
                                           (like, like, like, limit))]


def neighbors(id, depth=1, limit=200):
    seen, frontier, edges = {id}, {id}, {}
    with _con() as c:
        for _ in range(depth):
            nxt = set()
            for n in frontier:
                for r in c.execute("SELECT * FROM edges WHERE src=? OR dst=? LIMIT ?", (n, n, limit)):
                    edges[r["id"]] = dict(r)
                    nxt |= {r["src"], r["dst"]}
            frontier = nxt - seen
            seen |= nxt
        nodes = [dict(r) for r in c.execute(f"SELECT * FROM nodes WHERE id IN ({','.join('?' * len(seen))})", list(seen))]
    return {"nodes": nodes, "edges": list(edges.values())}


def graph(limit=400, q=""):
    if q:
        hits = find(q, 10)
        out = {"nodes": [], "edges": []}
        ids = set()
        for h in hits:
            g = neighbors(h["id"], 1)
            for n in g["nodes"]:
                if n["id"] not in ids:
                    ids.add(n["id"])
                    out["nodes"].append(n)
            out["edges"] += [e for e in g["edges"] if e not in out["edges"]]
        return out
    with _con() as c:
        nodes = [dict(r) for r in c.execute("SELECT * FROM nodes ORDER BY updated DESC LIMIT ?", (limit,))]
        ids = {n["id"] for n in nodes}
        edges = [dict(r) for r in c.execute("SELECT * FROM edges ORDER BY updated DESC LIMIT ?", (limit * 3,)) if r["src"] in ids and r["dst"] in ids]
    return {"nodes": nodes, "edges": edges}


def stats():
    with _con() as c:
        return {"nodes": c.execute("SELECT count(*) FROM nodes").fetchone()[0], "edges": c.execute("SELECT count(*) FROM edges").fetchone()[0]}


def import_atlas(g, collection_id=""):
    """Import a Paper Atlas graph (nodes with kind/title, edges with relation/evidence)."""
    for n in g.get("nodes", []):
        add_node(n.get("title") or n.get("label") or n["id"].split(":", 1)[-1], n.get("kind", "concept"),
                 notes=f"year {n['year']}" if n.get("year") else "", id=n["id"], source=f"atlas {collection_id}")
    for e in g.get("edges", []):
        add_edge(e["source"], e["target"], e.get("relation", "related"), str(e.get("evidence", ""))[:500], f"atlas {collection_id}")
    return stats()


TOOLS = [
    {"type": "function", "function": {"name": "kg_add", "description": "Add facts to the knowledge graph: nodes (label, type such as paper/concept/method/dataset/metric/person/project/claim) and edges (src label or id, rel, dst, evidence = paper id or file). Only add facts you have a source for.",
     "parameters": {"type": "object", "properties": {
         "nodes": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}, "type": {"type": "string"}, "notes": {"type": "string"}}, "required": ["label"]}},
         "edges": {"type": "array", "items": {"type": "object", "properties": {"src": {"type": "string"}, "rel": {"type": "string"}, "dst": {"type": "string"}, "evidence": {"type": "string"}}, "required": ["src", "rel", "dst"]}}}}}},
    {"type": "function", "function": {"name": "kg_query", "description": "Look up nodes in the knowledge graph by text and return them with their neighbours and edge evidence.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "depth": {"type": "integer"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "kg_import_atlas", "description": "Import a Paper Atlas collection's graph (papers, topics, citations) into the knowledge graph.",
     "parameters": {"type": "object", "properties": {"collection_id": {"type": "string"}}, "required": ["collection_id"]}}},
]


def _resolve(x, type_="concept"):
    if ":" in x:
        return x
    hits = find(x, 1)
    return hits[0]["id"] if hits and hits[0]["label"].lower() == x.lower() else add_node(x, type_, source="model")


def run(name, a, atlas=None):
    if name == "kg_add":
        ids = [add_node(n["label"], n.get("type") or "concept", n.get("notes", ""), source="model") for n in a.get("nodes") or []]
        for e in a.get("edges") or []:
            add_edge(_resolve(e["src"]), _resolve(e["dst"]), e["rel"], e.get("evidence", ""), "model")
        return {"added_nodes": ids, "added_edges": len(a.get("edges") or []), **stats()}
    if name == "kg_query":
        hits = find(a["text"], 5)
        return [neighbors(h["id"], int(a.get("depth") or 1)) for h in hits] or "No matching nodes."
    if name == "kg_import_atlas":
        return import_atlas(atlas.graph(a["collection_id"], 200), a["collection_id"])
    raise KeyError(name)
