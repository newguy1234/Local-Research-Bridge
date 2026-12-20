"""What the assistant learns about you over time: preferences, corrections and facts, kept in ./data/memory.jsonl
and added to every conversation. The model saves entries with `remember` (only when you state a preference or
correct it); thumbs-down feedback with a comment is saved as a correction. Edit or delete entries in Settings."""
import json
import threading
import time
import uuid
from pathlib import Path

FILE = Path(__file__).resolve().parent / "data" / "memory.jsonl"
FILE.parent.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()


def all_():
    if not FILE.exists():
        return []
    return [json.loads(l) for l in FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(items):
    FILE.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")


def add(text, type="preference", source="model"):
    with _lock:
        items = all_()
        same = next((i for i in items if " ".join(i["text"].lower().split()) == " ".join(text.lower().split())), None)
        if same:  # a repeat confirms it instead of adding a copy
            same["seen"] = same.get("seen", 1) + 1
            same["last"] = time.strftime("%Y-%m-%d %H:%M")
            _write(items)
            return "already remembered (confirmed again)"
        items.append({"id": uuid.uuid4().hex[:8], "type": type, "text": text.strip(), "source": source,
                      "created": time.strftime("%Y-%m-%d %H:%M")})
        _write(items)
    return "remembered"


def delete(mid):
    with _lock:
        _write([i for i in all_() if i["id"] != mid])


def edit(mid, text):
    with _lock:
        items = all_()
        for i in items:
            if i["id"] == mid:
                i["text"] = text
        _write(items)


def prompt_block(limit=60, query=""):
    """Corrections always; the rest by relevance to the current question (and how often confirmed), not all of it."""
    items = all_()
    if not items:
        return ""
    if query and len(items) > 12:
        import rag
        q = set(rag.tokens(query))
        def score(i):
            return (i["type"] == "correction") * 100 + len(q & set(rag.tokens(i["text"]))) * 3 + min(5, i.get("seen", 1)) + (i["type"] == "preference")
        rel = [i for i in items if i["type"] == "correction" or q & set(rag.tokens(i["text"]))]
        rest = sorted([i for i in items if i not in rel], key=lambda i: (i.get("seen", 1), i.get("created", "")), reverse=True)[:5]
        items = sorted(rel, key=score, reverse=True)[:min(limit, 15)] + rest
    else:
        items = items[-limit:]
    out = "What you have learned about this user (follow it):\n" + "\n".join(f"- ({i['type']}) {i['text']}" for i in items)
    prof = profile_block()
    return out + ("\n" + prof if prof else "")


# ------------------------------------------------------------------ learned without being told (local only)
PROFILE = FILE.parent / "profile.json"
LANG_NAME = {"yue": "Cantonese", "zh-Hans": "Mandarin (Simplified)", "zh-Hant": "Mandarin (Traditional)", "en": "English"}


def profile():
    try:
        return json.loads(PROFILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"messages": 0, "lang": {}, "topics": {}, "levels": {}, "skills": {}, "lengths": []}


def observe(question, lang="", level="", skills=()):
    """Update the profile from one message: language used, recurring topics (decayed, so interests can change),
    chosen depth, skills used, and how long the user's own messages are. No model call."""
    import rag
    with _lock:
        p = profile()
        p["messages"] = p.get("messages", 0) + 1
        lg = lang or "en"
        p["lang"][lg] = p["lang"].get(lg, 0) + 1
        topics = {k: v * 0.97 for k, v in p.get("topics", {}).items() if v * 0.97 > 0.3}
        for tok in set(t for t in rag.tokens(question) if len(t) > 3 and not t.isdigit()):
            topics[tok] = topics.get(tok, 0) + 1
        p["topics"] = dict(sorted(topics.items(), key=lambda x: -x[1])[:200])
        if level:
            p["levels"][level] = p["levels"].get(level, 0) + 1
        for s in skills or []:
            p["skills"][s] = p["skills"].get(s, 0) + 1
        p["lengths"] = (p.get("lengths", []) + [len(question)])[-50:]
        PROFILE.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    return p


def profile_block():
    p = profile()
    if p.get("messages", 0) < 5:
        return ""
    lines = []
    lang = max(p["lang"].items(), key=lambda x: x[1])[0] if p["lang"] else ""
    if lang and lang != "en" and p["lang"][lang] >= 3:
        lines.append(f"usually writes in {LANG_NAME.get(lang, lang)}")
    top = [k for k, v in sorted(p.get("topics", {}).items(), key=lambda x: -x[1]) if v >= 2][:12]
    if top:
        lines.append("recurring interests: " + ", ".join(top))
    if p.get("levels"):
        lv = max(p["levels"].items(), key=lambda x: x[1])[0]
        lines.append(f"usually asks for the '{lv}' depth")
    if p.get("skills"):
        lines.append("often uses: " + ", ".join(k for k, _ in sorted(p["skills"].items(), key=lambda x: -x[1])[:5]))
    if p.get("lengths") and sum(p["lengths"]) / len(p["lengths"]) < 80:
        lines.append("writes short messages: keep answers short unless asked")
    return ("Observed over " + str(p["messages"]) + " messages (a guide, not a rule; the user's words win): " + "; ".join(lines)) if lines else ""


def forget_profile():
    with _lock:
        PROFILE.unlink(missing_ok=True)


TOOLS = [{"type": "function", "function": {"name": "remember", "description": "Save something to remember about the user for future conversations: a preference they state, a correction they make, or a stable fact about their work. Not for ordinary task details.",
          "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "type": {"type": "string", "enum": ["preference", "correction", "fact"]}}, "required": ["text"]}}}]
