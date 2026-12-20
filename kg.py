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
         "nodes": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}, "type": {"type": "string", "description": "field, subfield, method, claim, paper, result, dataset, metric"}, "notes": {"type": "string", "description": "numbers and details, with the paper id"}, "parent": {"type": "string", "description": "the field/subfield/method this belongs under (label or id): builds the knowledge tree"}, "evidence": {"type": "string"}}, "required": ["label"]}},
         "edges": {"type": "array", "items": {"type": "object", "properties": {"src": {"type": "string"}, "rel": {"type": "string"}, "dst": {"type": "string"}, "evidence": {"type": "string"}}, "required": ["src", "rel", "dst"]}}}}}},
    {"type": "function", "function": {"name": "kg_query", "description": "Look up nodes in the knowledge graph by text and return them with their neighbours and edge evidence.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "depth": {"type": "integer"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "kg_tree", "description": "Show the knowledge tree under a field or subfield (field > subfield > method/claim/paper > our results), with evidence. Read it before planning; attach new nodes with kg_add parent=...",
     "parameters": {"type": "object", "properties": {"root": {"type": "string", "description": "a field/subfield label or id; default the AI-text forensics tree"}, "depth": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "kg_place", "description": "Classify an existing node into the knowledge tree (the closest field/subfield, or a new subfield if none fits; a result goes under its method). kg_add already does this for nodes added without parent.",
     "parameters": {"type": "object", "properties": {"node": {"type": "string", "description": "label or id"}}, "required": ["node"]}}},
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
        placed = []
        for nid, n in zip(ids, a.get("nodes") or []):
            if n.get("parent"):
                add_edge(nid, _resolve(n["parent"], "field"), "belongs_to", n.get("evidence", ""), "model")
            elif (n.get("type") or "concept") not in ("field", "project", "person"):
                placed.append(place(nid))  # the tree classifier puts it under the best branch
        for e in a.get("edges") or []:
            add_edge(_resolve(e["src"]), _resolve(e["dst"]), e["rel"], e.get("evidence", ""), "model")
        return {"added_nodes": ids, "added_edges": len(a.get("edges") or []), "placed": placed, **stats()}
    if name == "kg_query":
        hits = find(a["text"], 5)
        return [neighbors(h["id"], int(a.get("depth") or 1)) for h in hits] or "No matching nodes."
    if name == "kg_place":
        return place(_resolve(a["node"]))
    if name == "kg_tree":
        return tree(_resolve(a["root"], "field") if a.get("root") else "field:ai-text-forensics", int(a.get("depth") or 5))
    if name == "kg_import_atlas":
        return import_atlas(atlas.graph(a["collection_id"], 200), a["collection_id"])
    raise KeyError(name)


TREE_REL = ("belongs_to", "subfield_of")


def tree(root, max_depth=5, max_children=14, max_chars=6000):
    """Render the hierarchy under root: children are nodes with a belongs_to/subfield_of edge into a node, and results a
    method was tested in (tested_in_project). Each line: type, label, notes, evidence."""
    with _con() as c:
        node = {r["id"]: dict(r) for r in c.execute("SELECT * FROM nodes")}
        kids = {}
        for r in c.execute("SELECT * FROM edges"):
            if r["rel"] in TREE_REL:
                kids.setdefault(r["dst"], []).append((r["src"], r["evidence"]))
            elif r["rel"] == "tested_in_project":
                kids.setdefault(r["src"], []).append((r["dst"], r["evidence"]))
    out, seen = [], set()

    def walk(n, d, ev=""):
        if n in seen or n not in node or sum(map(len, out)) > max_chars:
            return
        seen.add(n)
        x = node[n]
        out.append("  " * d + f"- [{x['type']}] {x['label']}" + (f" — {x['notes'][:160]}" if x.get("notes") else "") + (f" ({ev[:90]})" if ev else ""))
        if d < max_depth:
            order = {"subfield": 0, "method": 1, "claim": 2, "paper": 3, "result": 4}
            for k, e in sorted(kids.get(n, []), key=lambda z: (order.get(node.get(z[0], {}).get("type"), 5), z[0]))[:max_children]:
                walk(k, d + 1, e)
    walk(root, 0)
    return "\n".join(out) or f"(empty tree under {root})"


def outline(q="", max_nodes=1500):
    """The hierarchy as nested JSON for the Knowledge tab: roots are nodes with no tree parent (fields first);
    each node: id, label, type, notes, evidence, children. q keeps only branches that match."""
    with _con() as c:
        node = {r["id"]: dict(r) for r in c.execute("SELECT id, label, type, notes FROM nodes")}
        kids, has_parent = {}, set()
        for r in c.execute("SELECT src, dst, rel, evidence FROM edges"):
            if r["rel"] in TREE_REL:
                kids.setdefault(r["dst"], []).append((r["src"], r["evidence"] or ""))
                has_parent.add(r["src"])
            elif r["rel"] == "tested_in_project":
                kids.setdefault(r["src"], []).append((r["dst"], r["evidence"] or ""))
                has_parent.add(r["dst"])
    order = {"field": 0, "subfield": 1, "method": 2, "claim": 3, "paper": 4, "result": 5}
    ql = q.lower().strip()
    count = [0]

    def build(n, ev, seen):
        if n in seen or n not in node or count[0] > max_nodes:
            return None
        seen = seen | {n}
        count[0] += 1
        x = node[n]
        ch = [y for y in (build(k, e, seen) for k, e in sorted(kids.get(n, []), key=lambda z: (order.get(node.get(z[0], {}).get("type"), 9), node.get(z[0], {}).get("label", "")))) if y]
        hit = not ql or ql in (x["label"] + " " + (x.get("notes") or "")).lower()
        if ql and not hit and not ch:
            return None
        return {"id": n, "label": x["label"], "type": x["type"], "notes": (x.get("notes") or "")[:400], "evidence": ev[:200],
                "children": ch, "size": 1 + sum(y["size"] for y in ch)}
    roots = [n for n in node if n not in has_parent and (n in kids or node[n]["type"] in ("field", "subfield"))]
    roots.sort(key=lambda n: (order.get(node[n]["type"], 9), node[n]["label"]))
    tree_ = [y for y in (build(r, "", set()) for r in roots) if y]
    loose = sum(1 for n in node if n not in has_parent and n not in kids and node[n]["type"] not in ("field", "subfield"))
    return {"roots": tree_, "loose": loose, "total": len(node)}


# ---- automatic placement in the knowledge tree (2026-12-18, user: "add it a tool classifier ... such that it can build these
# method trees on its own"). Design from the literature (abstracts read; in the paper library):
#  - LLM-guided aspect classification beats plain clustering or direct prompting for scientific-paper taxonomies
#    (Context-Aware Hierarchical Taxonomy Generation, EMNLP 2025, 10.18653/v1/2025.emnlp-main.788);
#  - tool-grounded LLM agents with structural validity checks, not free-form generation (arXiv 2611.13966).
# So: retrieve the closest branches by text (each branch = its label, notes and its children's labels), let a small CPU
# model choose one or propose a new subfield, then check the choice against the type order in code.
import json as _json
import math as _math
import urllib.request as _url
from collections import Counter as _Counter

PLACER_MODEL = "qwen3:1.7b"   # CPU (num_gpu 0): the GPU stays with the worker and its jobs
PARENT_TYPES = {"result": ("method",), "subfield": ("field", "subfield"), "field": ()}
DEFAULT_PARENTS = ("field", "subfield")  # paper, method, claim, dataset, metric, concept


def _toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2]


def _cands(nid, ntype):
    allowed = PARENT_TYPES.get(ntype, DEFAULT_PARENTS)
    with _con() as c:
        nodes = {r["id"]: dict(r) for r in c.execute("SELECT * FROM nodes")}
        kids = {}
        for r in c.execute("SELECT src,dst,rel FROM edges"):
            if r["rel"] in TREE_REL:
                kids.setdefault(r["dst"], []).append(r["src"])
    docs = {}
    for i, n in nodes.items():
        if n["type"] in allowed and i != nid:
            docs[i] = " ".join([n["label"], n.get("notes") or ""] + [nodes[k]["label"] for k in kids.get(i, []) if k in nodes])
    return nodes, docs


def _rank(text, docs, k=6):
    q = _Counter(_toks(text))
    df = _Counter(w for d in docs.values() for w in set(_toks(d)))
    N = len(docs) + 1
    idf = {w: _math.log(N / (1 + f)) + 1 for w, f in df.items()}
    def vec(c):
        v = {w: (1 + _math.log(n)) * idf.get(w, _math.log(N) + 1) for w, n in c.items()}
        s = _math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / s for w, x in v.items()}
    qv = vec(q)
    sc = {i: sum(qv.get(w, 0) * x for w, x in vec(_Counter(_toks(d))).items()) for i, d in docs.items()}
    return sorted(sc.items(), key=lambda z: -z[1])[:k]


def _ask(prompt):
    body = {"model": PLACER_MODEL, "stream": False, "think": False, "format": "json", "messages": [{"role": "user", "content": prompt}],
            "options": {"num_gpu": 0, "temperature": 0, "num_ctx": 4096, "num_predict": 200}}
    r = _url.urlopen(_url.Request("http://127.0.0.1:11434/api/chat", _json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180)
    return _json.loads(_json.loads(r.read())["message"]["content"])


def place(nid, use_llm=True):
    """Attach node nid under the best parent: retrieval, then the small model's choice (or a new subfield), then a type check."""
    with _con() as c:
        n = c.execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
        if not n:
            return {"error": f"no node {nid}"}
        n = dict(n)
        if c.execute("SELECT 1 FROM edges WHERE src=? AND rel IN ('belongs_to','subfield_of')", (nid,)).fetchone():
            return {"placed": nid, "note": "already in the tree"}
    if use_llm and n["type"] != "result":
        try:
            r = place_topdown(nid)
            if r:
                return r
        except Exception:  # noqa: BLE001  (model unavailable: fall back to retrieval)
            pass
    nodes, docs = _cands(nid, n["type"])
    if not docs:
        return {"error": "no possible parent in the tree"}
    top = _rank(n["label"] + " " + (n.get("notes") or ""), docs)
    choice, how = top[0][0], f"retrieval {top[0][1]:.2f}"
    if use_llm:
        menu = "\n".join(f"{j + 1}. [{nodes[i]['type']}] {nodes[i]['label']}" for j, (i, _) in enumerate(top))
        fields = [i for i, x in nodes.items() if x["type"] == "field"]
        try:
            a = _ask(f"""Place a new item in a research knowledge tree.
ITEM [{n['type']}]: {n['label']}
{(n.get('notes') or '')[:400]}

CANDIDATE PARENTS (best text matches first):
{menu}

Answer JSON only: {{"choice": <number of the best parent>, "new_subfield": "<a short name, ONLY if none of the candidates fits and the item is not a result>", "why": "<few words>"}}""")
            new = str(a.get("new_subfield") or "").strip()
            if new and n["type"] != "result" and len(new) < 80:
                anc = next((i for i, _ in top if nodes[i]["type"] in ("field", "subfield")), fields[0] if fields else None)
                if anc:
                    parent_field = anc if nodes[anc]["type"] == "field" else next(
                        (e["dst"] for e in neighbors(anc, 1)["edges"] if e["src"] == anc and e["rel"] == "subfield_of"), anc)
                    sid = add_node(new, "subfield", f"made by the placer for: {n['label'][:80]}", source="placer")
                    add_edge(sid, parent_field, "subfield_of", "placer", "placer")
                    choice, how = sid, f"new subfield under {nodes[parent_field]['label']} ({a.get('why', '')})"
            else:
                k = int(a.get("choice") or 1) - 1
                if 0 <= k < len(top):
                    choice, how = top[k][0], f"model's choice ({a.get('why', '')}); retrieval {top[k][1]:.2f}"
        except Exception as e:  # noqa: BLE001  (Ollama down or bad JSON: keep the retrieval choice and say so)
            how += f"; model unavailable ({type(e).__name__})"
    ptype = (nodes.get(choice) or {}).get("type") or "subfield"
    if ptype not in PARENT_TYPES.get(n["type"], DEFAULT_PARENTS):
        return {"error": f"refused: a {n['type']} cannot go under a {ptype}"}
    add_edge(nid, choice, "belongs_to", "placer: " + how[:120], "placer")
    return {"placed": n["label"], "under": (nodes.get(choice) or {}).get("label", choice), "how": how}



def _children(nodes, kids, i):
    return [k for k in kids.get(i, []) if nodes.get(k, {}).get("type") in ("field", "subfield")]


def place_topdown(nid):
    """Top-down placement for papers, methods, claims, subfields: at each level the small model sees only the current
    branch's subfields (with what each contains) and picks one, stops here, or opens a new subfield here."""
    with _con() as c:
        nodes = {r["id"]: dict(r) for r in c.execute("SELECT * FROM nodes")}
        kids = {}
        for r in c.execute("SELECT src,dst,rel FROM edges"):
            if r["rel"] in TREE_REL:
                kids.setdefault(r["dst"], []).append(r["src"])
    n = nodes[nid]
    item = f"[{n['type']}] {n['label']}\n{(n.get('notes') or '')[:400]}"
    fields = [i for i, x in nodes.items() if x["type"] == "field" and i != nid]
    cur, path = None, []
    for depth in range(5):
        opts = fields if cur is None else _children(nodes, kids, cur)
        opts = [o for o in opts if o != nid]
        if not opts:
            break
        desc = "\n".join(f"{j + 1}. {nodes[o]['label']}: contains " + (", ".join(nodes[k]["label"][:50] for k in kids.get(o, [])[:6]) or "(empty)")
                         for j, o in enumerate(opts))
        here = "" if cur is None else f'0 = stop here, under "{nodes[cur]["label"]}" (none of the options is more specific)\n'
        a = _ask(f"""Classify a research item into a knowledge tree, one level at a time.
ITEM {item}

Which branch does it belong to? First name the item's main aspect (what problem it addresses), then choose.
{here}{desc}

Answer JSON only: {{"aspect": "<the item's main topic in a few words>", "choice": <number>, "new_subfield": "<a short name, ONLY if the item clearly does not fit any option{'' if cur is None else ' nor here'}>"}}""")
        new = str(a.get("new_subfield") or "").strip()
        try:
            k = int(a.get("choice"))
        except (TypeError, ValueError):
            k = -1
        if new and cur is not None and len(new) < 80 and not (1 <= k <= len(opts)):
            sid = add_node(new, "subfield", f"made by the placer for: {n['label'][:80]}", source="placer")
            add_edge(sid, cur, "subfield_of", "placer", "placer")
            path.append(new + " (new)")
            cur = sid
            break
        if 1 <= k <= len(opts):
            cur = opts[k - 1]
            path.append(nodes[cur]["label"])
            continue
        break
    if cur is None:
        return None
    add_edge(nid, cur, "subfield_of" if n["type"] == "subfield" else "belongs_to", "placer: " + " > ".join(path)[:200], "placer")
    return {"placed": n["label"], "under": " > ".join(path), "how": "top-down by the small model"}
