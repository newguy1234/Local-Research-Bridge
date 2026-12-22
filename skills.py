"""Skills: instruction packs (SKILL.md with name/description front matter).
Loaded from ./skills and any folder listed in skills_paths.json (add your Muse
skills folder there if you want to share skills with it; nothing is read by default)."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def roots():
    r = [HERE / "skills"]
    extra = HERE / "skills_paths.json"
    if extra.exists():
        r += [Path(p) for p in json.loads(extra.read_text(encoding="utf-8"))]
    return r


def load():
    out = {}
    for root in roots():
        for f in sorted(root.glob("*/SKILL.md")) if root.exists() else []:
            text = f.read_text(encoding="utf-8", errors="replace")
            m = re.match(r"---\s*\n(.*?)\n---\s*\n(.*)", text, re.S)
            meta, body = ({}, text) if not m else (dict(
                (k.strip(), v.strip()) for k, v in (l.split(":", 1) for l in m.group(1).splitlines() if ":" in l)), m.group(2))
            name = meta.get("name") or f.parent.name
            out.setdefault(name, {"name": name, "description": meta.get("description", "")[:400], "body": body.strip(),
                                  "path": str(f), "source": "app" if root == HERE / "skills" else str(root)})
    return out


STATS = HERE / "data" / "skill_stats.json"


def stats():
    try:
        return json.loads(STATS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def record_use(name):
    """Count a load, so the Skills tab can show which skills are used and which never are."""
    import time
    s = stats()
    e = s.setdefault(name, {"uses": 0})
    e["uses"] += 1
    e["last"] = time.strftime("%Y-%m-%d %H:%M")
    STATS.parent.mkdir(exist_ok=True)
    STATS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def menu(sk, width=90):
    """'name: description' lines for the system prompt."""
    return "\n".join(f"- {n}: {v['description'][:width]}" for n, v in sk.items())
