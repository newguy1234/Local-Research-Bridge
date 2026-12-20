"""Error recovery for goal runs: classify a failure, decide what to change before trying again, and stop (status
'blocked') instead of sending the same failing request forever. Also crash checkpoints: a round that was running
when the process died is detected on the next start, and a round that keeps crashing blocks the goal.

Policy per error class: (max consecutive failures before 'blocked', base wait in seconds, what changes on retry)."""
import hashlib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

CLASSES = [  # first match wins
    ("model_missing", re.compile(r"(?i)model ['\"]?[\w.:/-]+['\"]? not found|pull model|no such model")),
    ("context_overflow", re.compile(r"(?i)no user query|context (length|window)|exceeds? (the )?(context|maximum)|too many tokens|"
                                    r"prompt is too long|input length|truncat|kv cache|num_ctx")),
    ("out_of_memory", re.compile(r"(?i)out of memory|\boom\b|cudaMalloc|insufficient memory|failed to allocate|memory layout cannot be allocated")),
    ("ollama_unreachable", re.compile(r"(?i)connection refused|ollama not reachable|errno 61|errno 111|remote end closed|"
                                      r"connection reset|urlopen error|name or service not known|no such host")),
    ("timeout", re.compile(r"(?i)timed? ?out|timeout|no answer from the model")),
    ("bad_output", re.compile(r"(?i)json|expecting value|keyerror|parse")),
]
POLICY = {
    "model_missing": (1, 0, "the model is not installed in Ollama: pull it (Models tab) or choose another, then resume"),
    "context_overflow": (3, 10, "halve the context given to the planner/critic and shorten old tool results"),
    "out_of_memory": (3, 60, "halve the context and unload other models"),
    "ollama_unreachable": (8, 60, "wait for Ollama to come back (start it, or check the network)"),
    "timeout": (3, 30, "retry with a smaller context"),
    "bad_output": (3, 10, "retry; the model's reply could not be read"),
    "crash": (3, 30, "the app stopped in the middle of this round; retrying it"),
    "other": (3, 30, "retry once the cause is fixed"),
}
CTX_FLOOR = 4096


def classify(err):
    text = f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else str(err)
    for name, pat in CLASSES:
        if pat.search(text):
            return name
    return "other"


def fingerprint(err):
    """Same failure = same class and same message without numbers, paths or ids."""
    text = str(err)
    text = re.sub(r"0x[0-9a-f]+|\d+|/[^\s'\"]+|[0-9a-f]{8,}", "#", text.lower())[:300]
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def on_error(g, err):
    """Record a failure on the goal dict and decide. Returns (action, wait_s, message); action is 'retry' or 'block'.
    The same failure (class + fingerprint) is never retried more than its class allows, and any change made for the
    retry (smaller context) is stored on the goal so the next request really differs."""
    cls, fp = classify(err), fingerprint(err)
    rec = g.setdefault("recovery", {"streak": 0, "class": "", "fp": "", "history": [], "ctx_scale": 1.0})
    if rec.get("class") == cls and rec.get("fp") == fp:
        rec["streak"] += 1
    else:
        rec.update(streak=1, **{"class": cls, "fp": fp})
    limit, base_wait, fix = POLICY.get(cls, POLICY["other"])
    if cls in ("context_overflow", "out_of_memory", "timeout"):
        rec["ctx_scale"] = max(0.125, rec.get("ctx_scale", 1.0) / 2)  # the next request is smaller, not the same
    rec["history"] = (rec.get("history", []) + [{"t": datetime.now().isoformat(timespec="seconds"), "class": cls,
                                                  "round": g.get("round"), "msg": str(err)[:300]}])[-30:]
    if rec["streak"] >= limit:
        return "block", 0, f"{cls} {rec['streak']}x in a row ({str(err)[:200]}). Fix: {fix}."
    return "retry", min(900, base_wait * 2 ** (rec["streak"] - 1)), f"{cls} ({rec['streak']}/{limit}): {fix}"


def on_success(g):
    rec = g.get("recovery")
    if rec:
        rec.update(streak=0, **{"class": "", "fp": ""})
        rec["ctx_scale"] = min(1.0, rec.get("ctx_scale", 1.0) * 2)  # grow back step by step once things work


def ctx_scale(g):
    return (g.get("recovery") or {}).get("ctx_scale", 1.0)


# ------------------------------------------------------------------ crash checkpoints
def _cp(gdir):
    return Path(gdir) / "checkpoint.json"


def begin(gdir, g, phase):
    """Written before a round starts and removed when it ends (also on errors and pauses). If the file is still
    there at the next start, the process died during that round."""
    _cp(gdir).write_text(json.dumps({"round": g.get("round"), "phase": phase, "pid": os.getpid(),
                                     "started": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")


def end(gdir):
    try:
        _cp(gdir).unlink()
    except FileNotFoundError:
        pass


def crashed(gdir):
    """The checkpoint of a round that never ended (its process is gone), or None."""
    p = _cp(gdir)
    if not p.exists():
        return None
    try:
        cp = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"round": None, "phase": "?"}
    if cp.get("pid") == os.getpid():
        return None
    return cp


# ------------------------------------------------------------------ prompt fitting
def fit_prompt(text, budget_tokens, est):
    """Keep a long prompt inside the budget: keep its start (the brief) and its end (the newest evidence) and cut the
    middle, saying so, instead of letting Ollama drop the start silently."""
    if est(text) <= budget_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:  # the longest head+tail that fits
        mid = (lo + hi + 1) // 2
        cand = text[:int(mid * 0.4)] + text[len(text) - int(mid * 0.6):]
        lo, hi = (mid, hi) if est(cand) <= budget_tokens - 60 else (lo, mid - 1)
    head, tail = text[:int(lo * 0.4)], text[len(text) - int(lo * 0.6):]
    return head + f"\n\n[... {len(text) - len(head) - len(tail)} characters cut from the middle to fit the context ...]\n\n" + tail
