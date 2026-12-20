"""Per-round context sizing for goal runs.

A worker round runs at one context size (Ollama reloads the model whenever it changes, so it never changes inside a
round). After each round the measured peak use decides the next round's size: grow one step when the round filled
its context or had to trim its history, shrink one step after two rounds that used little of it. The size only ever
changes between rounds, only to a size that fits the GPU, and never above the model's own maximum.
"""
import json
from pathlib import Path

GROW_AT = 0.80      # peak use above this share of the context: next round gets twice the context
SHRINK_AT = 0.35    # peak use below this share ...
SHRINK_AFTER = 2    # ... in this many rounds in a row: next round gets half
MIN_CTX = 16384     # never planned below this (error recovery may still go lower)
MAX_CTX = 131072


def after_round(state, ctx, frac, trimmed):
    """The plan for the next round from this round's context size, peak use (share of ctx) and whether history
    was trimmed. state: the model's previous plan ({} at first)."""
    state = dict(state or {})
    if not ctx:
        return state
    low = int(state.get("low", 0))
    if trimmed or frac >= GROW_AT:
        target, low, why = min(MAX_CTX, ctx * 2), 0, "history trimmed" if trimmed else f"used {frac:.0%}"
    elif frac < SHRINK_AT:
        low += 1
        if low >= SHRINK_AFTER:
            target, low, why = max(MIN_CTX, ctx // 2), 0, f"used under {SHRINK_AT:.0%} for {SHRINK_AFTER} rounds"
        else:
            target, why = ctx, f"used {frac:.0%}, low; one more such round halves it"
    else:
        target, low, why = ctx, 0, f"used {frac:.0%}"
    return {"ctx": target, "low": low, "why": why, "last": {"ctx": ctx, "frac": round(frac, 3), "trimmed": bool(trimmed)}}


def choose(target, fits, model_max=0):
    """The context to start the next round with: the planned size, halved until it fits the GPU (fits(ctx) -> bool),
    capped at the model's own maximum. None: no plan, or nothing from MIN_CTX up fits (leave it to the app's auto)."""
    if not target:
        return None
    c = min(int(target), int(model_max)) if model_max else int(target)
    while c > MIN_CTX and not fits(c):
        c //= 2
    return c if c >= MIN_CTX and fits(c) else None


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(path, plans):
    Path(path).write_text(json.dumps(plans, indent=1), encoding="utf-8")
