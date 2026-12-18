"""Graph of the shared paper library ("library space").

build()   reads ClaudePaperLibrary/papers.jsonl and writes into the knowledge graph (source="library"):
          topic nodes (tags used by >= 2 papers, evidence tags left out), project nodes, paper nodes,
          edges paper -about-> topic, paper -used_in-> project, topic -co_occurs-> topic (weight in evidence).
          Also writes data/library_map.html: a standalone map of the topics (size = papers, links = shared papers).
overview() a text map for the model: biggest topics, their neighbours, thin topics (few PDFs read), recent adds by
          the local agent. The model uses it to see where the library is thin before discovering papers."""
import json
import sqlite3
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import guard
import kg

LIB = guard.library_path() / "papers.jsonl"
HERE = Path(__file__).resolve().parent
MAP = HERE / "data" / "library_map.html"
META = {"cited-link", "metadata-online", "search-hit", "abstract-only", "needs-metadata", "read-pdf", "paper-reader",
        "webfetch", "discussed", "cited-in-bib", "local-agent", "us-university", "top-institution", "backfill"}


def _papers():
    out = []
    for line in LIB.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("title") and not guard.private_paper(r):  # university/PhD work stays hidden
            r["topics"] = [t for t in (r.get("tags") or []) if t and t.lower() not in META]
            out.append(r)
    return out


def build(min_topic=2):
    t0 = time.time()
    ps = _papers()
    cnt = Counter(t for p in ps for t in set(p["topics"]))
    keep = {t for t, n in cnt.items() if n >= min_topic}
    co = Counter()
    for p in ps:
        for a, b in combinations(sorted(set(p["topics"]) & keep), 2):
            co[(a, b)] += 1
    now = time.time()
    nodes, edges = {}, []
    for t in keep:
        nodes[f"topic:{t}"] = (t, "topic", f"{cnt[t]} papers")
    for p in ps:
        pid = "paper:" + p["id"]
        nodes[pid] = (p["title"][:200], "paper", f"{p.get('year', '')} · {', '.join((p.get('authors') or [])[:3])}"
                      + (" · PDF" if p.get("library_pdf") else "") + (f" · {p['summary'][:300]}" if p.get("summary") else ""))
        for t in set(p["topics"]) & keep:
            edges.append((pid, f"topic:{t}", "about", ""))
        for pr in p.get("projects") or []:
            nodes[f"project:{pr}"] = (pr, "project", "")
            edges.append((pid, f"project:{pr}", "used_in", ""))
    for (a, b), n in co.items():
        if n >= 2:
            edges.append((f"topic:{a}", f"topic:{b}", "co_occurs", f"{n} shared papers"))
    with kg._lock, kg._con() as c:  # bulk, replacing the previous library layer only
        c.execute("DELETE FROM edges WHERE source='library'")
        c.execute("DELETE FROM nodes WHERE source='library' AND id NOT IN (SELECT src FROM edges UNION SELECT dst FROM edges)")
        c.executemany("""INSERT INTO nodes(id,label,type,notes,source,updated) VALUES(?,?,?,?, 'library', ?)
                         ON CONFLICT(id) DO UPDATE SET label=excluded.label, notes=excluded.notes, updated=excluded.updated""",
                      [(i, l, ty, no, now) for i, (l, ty, no) in nodes.items()])
        c.executemany("""INSERT INTO edges(src,dst,rel,evidence,source,updated) VALUES(?,?,?,?, 'library', ?)
                         ON CONFLICT(src,dst,rel) DO UPDATE SET evidence=excluded.evidence, updated=excluded.updated""",
                      [e + (now,) for e in edges])
    _write_map(cnt, keep, co, ps)
    return f"Library graph: {len(ps)} papers, {len(keep)} topics, {len(edges)} edges in {time.time() - t0:.1f}s. Map: {MAP}"


def overview(top=25, focus=""):
    ps = _papers()
    cnt = Counter(t for p in ps for t in set(p["topics"]))
    pdf = Counter(t for p in ps if p.get("library_pdf") for t in set(p["topics"]))
    nb = defaultdict(Counter)
    for p in ps:
        for a, b in combinations(sorted(set(p["topics"])), 2):
            nb[a][b] += 1
            nb[b][a] += 1
    lines = [f"Library: {len(ps)} papers, {sum(1 for p in ps if p.get('library_pdf'))} with PDFs, {len(cnt)} topics."]
    if focus:
        f = focus.lower()
        hits = [t for t in cnt if f in t.lower()]
        for t in sorted(hits, key=lambda t: -cnt[t])[:10]:
            lines.append(f"- {t}: {cnt[t]} papers ({pdf[t]} PDFs); near: {', '.join(x for x, _ in nb[t].most_common(6))}")
        rel = [p for p in ps if any(f in t.lower() for t in p["topics"]) or f in p["title"].lower()]
        rel.sort(key=lambda p: str(p.get("year", "")), reverse=True)
        lines.append(f"{len(rel)} papers match '{focus}'; newest: " + "; ".join(f"{p['title'][:70]} ({p.get('year', '')})" for p in rel[:8]))
        return "\n".join(lines)
    lines.append("Biggest topics (papers / PDFs / neighbours):")
    for t, n in cnt.most_common(top):
        lines.append(f"- {t}: {n} / {pdf[t]} / {', '.join(x for x, _ in nb[t].most_common(4))}")
    thin = [t for t, n in cnt.items() if n >= 3 and pdf[t] == 0]
    lines.append("Topics with papers but no PDF read: " + ", ".join(sorted(thin, key=lambda t: -cnt[t])[:20]))
    mine = [p for p in ps if "local-agent" in (p.get("tags") or [])]
    lines.append(f"Added by the local agent: {len(mine)}" + ("; latest: " + "; ".join(p["title"][:60] for p in mine[-5:]) if mine else ""))
    return "\n".join(lines)


def _write_map(cnt, keep, co, ps, top=150):
    tops = [t for t, _ in cnt.most_common() if t in keep][:top]
    idx = {t: i for i, t in enumerate(tops)}
    nodes = [{"id": t, "n": cnt[t]} for t in tops]
    links = [{"s": idx[a], "t": idx[b], "w": n} for (a, b), n in co.items() if a in idx and b in idx and n >= 2]
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Library map</title><style>
body{margin:0;background:#1e1e1e;color:#ddd;font:12px system-ui}#i{position:fixed;left:10px;top:8px;opacity:.8}
canvas{display:block}</style></head><body><div id="i">Library map: TOTAL papers, TOPICS topics (circle = papers, line = shared papers). Drag to move, wheel to zoom, click a topic to highlight.</div>
<canvas id="c"></canvas><script>
const N=NODES,L=LINKS,c=document.getElementById('c'),x=c.getContext('2d');let W,H,z=1,ox=0,oy=0,sel=-1,drag=null;
function rs(){W=c.width=innerWidth;H=c.height=innerHeight}rs();onresize=rs;
N.forEach((n,i)=>{const a=i*2.4;n.x=Math.cos(a)*(50+i*3);n.y=Math.sin(a)*(50+i*3);n.vx=n.vy=0;n.r=4+Math.sqrt(n.n)*1.6});
function step(){for(let i=0;i<N.length;i++)for(let j=i+1;j<N.length;j++){const a=N[i],b=N[j];let dx=a.x-b.x,dy=a.y-b.y,d=Math.hypot(dx,dy)+.1,f=900/(d*d);a.vx+=dx/d*f;a.vy+=dy/d*f;b.vx-=dx/d*f;b.vy-=dy/d*f}
L.forEach(l=>{const a=N[l.s],b=N[l.t],dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)+.1,f=(d-90)*.004*Math.log(1+l.w);a.vx+=dx/d*f;a.vy+=dy/d*f;b.vx-=dx/d*f;b.vy-=dy/d*f});
N.forEach(n=>{n.vx-=n.x*.002;n.vy-=n.y*.002;if(n!==drag){n.x+=n.vx;n.y+=n.vy}n.vx*=.8;n.vy*=.8})}
function draw(){x.setTransform(1,0,0,1,0,0);x.clearRect(0,0,W,H);x.setTransform(z,0,0,z,W/2+ox,H/2+oy);
const nb=new Set();if(sel>=0)L.forEach(l=>{if(l.s==sel)nb.add(l.t);if(l.t==sel)nb.add(l.s)});
L.forEach(l=>{const on=sel<0||l.s==sel||l.t==sel;x.strokeStyle=on?'rgba(217,119,87,'+Math.min(.9,.1+l.w/20)+')':'rgba(120,120,120,.05)';x.lineWidth=Math.min(4,.3+l.w/8);x.beginPath();x.moveTo(N[l.s].x,N[l.s].y);x.lineTo(N[l.t].x,N[l.t].y);x.stroke()});
N.forEach((n,i)=>{const on=sel<0||i==sel||nb.has(i);x.globalAlpha=on?1:.15;x.fillStyle=i==sel?'#d97757':'#6a9fb5';x.beginPath();x.arc(n.x,n.y,n.r,0,7);x.fill();
if(on&&(n.r>9||sel>=0||z>1.6)){x.fillStyle='#eee';x.fillText(n.id+' ('+n.n+')',n.x+n.r+2,n.y+3)}x.globalAlpha=1})}
function loop(){step();draw();requestAnimationFrame(loop)}loop();
function at(e){const px=(e.clientX-W/2-ox)/z,py=(e.clientY-H/2-oy)/z;return N.findIndex(n=>Math.hypot(n.x-px,n.y-py)<n.r+3)}
let pan=null;c.onmousedown=e=>{const i=at(e);if(i>=0){drag=N[i];sel=i}else{pan=[e.clientX-ox,e.clientY-oy];sel=-1}};
c.onmousemove=e=>{if(drag){drag.x=(e.clientX-W/2-ox)/z;drag.y=(e.clientY-H/2-oy)/z}else if(pan){ox=e.clientX-pan[0];oy=e.clientY-pan[1]}};
onmouseup=()=>{drag=null;pan=null};c.onwheel=e=>{z*=e.deltaY<0?1.1:.9;e.preventDefault()};
</script></body></html>"""
    html = (html.replace("NODES", json.dumps(nodes)).replace("LINKS", json.dumps(links))
            .replace("TOTAL", str(len(ps))).replace("TOPICS", str(len(tops))))
    MAP.write_text(html, encoding="utf-8")


TOOLS = [
    {"type": "function", "function": {"name": "library_map", "description": "Map of the shared paper library: biggest topics and how they connect, topics with no PDF read, what the local agent added. Give focus (a topic word) to see one area. Call it before discovering papers to find where the library is thin; call it with rebuild=true after adding papers to update the graph.",
     "parameters": {"type": "object", "properties": {"focus": {"type": "string"}, "rebuild": {"type": "boolean"}}}}},
]


def run(a):
    out = build() + "\n" if a.get("rebuild") else ""
    return out + overview(focus=a.get("focus", ""))


if __name__ == "__main__":
    print(build())
    print(overview())
