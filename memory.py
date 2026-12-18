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
        if any(i["text"].strip().lower() == text.strip().lower() for i in items):
            return "already remembered"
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


def prompt_block(limit=60):
    items = all_()[-limit:]
    if not items:
        return ""
    return "What you have learned about this user (follow it):\n" + "\n".join(f"- ({i['type']}) {i['text']}" for i in items)


TOOLS = [{"type": "function", "function": {"name": "remember", "description": "Save something to remember about the user for future conversations: a preference they state, a correction they make, or a stable fact about their work. Not for ordinary task details.",
          "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "type": {"type": "string", "enum": ["preference", "correction", "fact"]}}, "required": ["text"]}}}]
