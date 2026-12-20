"""The standard template every goal starts from, its task board, its score history, and goal changes the critic
proposes. Generic: nothing here knows about any particular kind of project.

Template (filled by the planner, edited and approved by the user):
  objective, success_criteria[], deliverables[], constraints[], assumptions[], risks[],
  metric {name, direction: max|min, initial, target, unit} or null for goals without a number,
  budget {hours, rounds, llm_calls}

Task board: tasks {id, title, depends_on[], impact, feasibility, cost (1-5), check (C1.. or ''), status, attempts,
evidence, verified}. Status is one of pending, active, done, blocked, failed; three levels are kept apart:
  attempted  = a round worked on it (attempts > 0)
  done       = the critic says it is complete AND quotes evidence from this round's outputs
  verified   = its linked check passed when the app ran it (only the app sets this)

Scores: a number enters the history only if that exact number appears in an output the app saw (check output, tool
output, job log). The app never invents progress: without a metric, progress is milestones verified / milestones."""
import re
from datetime import datetime

STATUSES = ("pending", "active", "done", "blocked", "failed")
MAX_TASKS = 24


def blank(goal_text="", hours=0):
    return {"objective": goal_text.strip(), "success_criteria": [], "deliverables": [], "constraints": [], "assumptions": [],
            "risks": [], "metric": None, "budget": {"hours": hours or 0, "rounds": 0, "llm_calls": 0}}


def _strs(v, n=12, w=300):
    return [str(x).strip()[:w] for x in (v or []) if str(x).strip()][:n] if isinstance(v, list) else []


def _num(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def normalize(t, goal_text="", hours=0):
    """Any planner output -> a complete, safe template."""
    t = t if isinstance(t, dict) else {}
    out = blank(goal_text, hours)
    out["objective"] = str(t.get("objective") or goal_text).strip()[:2000]
    for k in ("success_criteria", "deliverables", "constraints", "assumptions", "risks"):
        out[k] = _strs(t.get(k))
    m = t.get("metric")
    if isinstance(m, dict) and str(m.get("name", "")).strip():
        out["metric"] = {"name": str(m["name"])[:80], "direction": "min" if str(m.get("direction", "")).lower().startswith("min") else "max",
                         "initial": _num(m.get("initial")), "target": _num(m.get("target")), "unit": str(m.get("unit") or "")[:20]}
    b = t.get("budget") if isinstance(t.get("budget"), dict) else {}
    out["budget"] = {"hours": _num(b.get("hours")) or hours or 0, "rounds": int(_num(b.get("rounds")) or 0), "llm_calls": int(_num(b.get("llm_calls")) or 0)}
    return out


def missing(t):
    """What a good goal still lacks (shown to the user before approval)."""
    gaps = []
    if not t.get("success_criteria"):
        gaps.append("success criteria (how will we know it is done?)")
    if not t.get("deliverables"):
        gaps.append("deliverables (what exists at the end?)")
    if t.get("metric") and t["metric"].get("target") is None:
        gaps.append(f"a target for {t['metric']['name']}")
    if not t.get("constraints"):
        gaps.append("constraints (what must not change, limits)")
    return gaps


# ------------------------------------------------------------------ task board
def _clamp(v, d=3):
    n = _num(v)
    return int(min(5, max(1, n))) if n is not None else d


def make_tasks(raw, n_checks=0):
    """Planner tasks -> board. depends_on may be given as 1-based numbers or task titles; cycles are cut."""
    raw = [x if isinstance(x, dict) else {"title": str(x)} for x in (raw or []) if str(x).strip()][:MAX_TASKS]
    titles = [str(x.get("title") or x.get("task") or "").strip()[:200] for x in raw]
    tasks = []
    for i, (x, title) in enumerate(zip(raw, titles)):
        if not title:
            continue
        deps = []
        for d in x.get("depends_on") or []:
            j = int(d) - 1 if str(d).strip().isdigit() else (titles.index(str(d).strip()) if str(d).strip() in titles else -1)
            if 0 <= j < i:  # only earlier tasks: no cycles
                deps.append(f"T{j + 1}")
        chk = str(x.get("check") or "").strip().upper()
        tasks.append({"id": f"T{i + 1}", "title": title, "depends_on": deps, "impact": _clamp(x.get("impact")),
                      "feasibility": _clamp(x.get("feasibility")), "cost": _clamp(x.get("cost")),
                      "check": chk if re.fullmatch(r"C\d+", chk) and int(chk[1:]) <= max(n_checks, 1) else "",
                      "status": "pending", "attempts": 0, "evidence": "", "verified": False})
    return tasks


def from_plan(plan):
    """Older goals have a plain plan list: make it a linear board."""
    return make_tasks([{"title": p, "depends_on": [i] if i else []} for i, p in enumerate(plan or [])])


def priority(t):
    """Higher first: impact and feasibility up, cost down; tasks tried and failed drop a little each time."""
    return t["impact"] * 2 + t["feasibility"] - t["cost"] - 0.5 * t.get("attempts", 0)


def ready(tasks):
    done = {t["id"] for t in tasks if t["status"] == "done"}
    return [t for t in tasks if t["status"] in ("pending", "active") and all(d in done for d in t["depends_on"])]


def next_task(tasks):
    r = sorted(ready(tasks), key=lambda t: (-priority(t), t["id"]))
    return r[0] if r else None


def board_text(tasks, limit=14):
    if not tasks:
        return "(no task board)"
    mark = {"done": "x", "active": ">", "pending": " ", "blocked": "!", "failed": "-"}
    rows = [f"[{mark[t['status']]}] {t['id']} {t['title']}" + (f" (needs {', '.join(t['depends_on'])})" if t["depends_on"] and t["status"] != "done" else "")
            + (" VERIFIED" if t.get("verified") else "") + (f" · tried {t['attempts']}x" if t.get("attempts") else "") for t in tasks[:limit]]
    return "\n".join(rows)


def start_round(g):
    """Mark the most valuable ready task active and return it (None when nothing is ready)."""
    tasks = g.get("tasks") or []
    for t in tasks:
        if t["status"] == "active":
            t["status"] = "pending"
    t = next_task(tasks)
    if t:
        t["status"] = "active"
        t["attempts"] = t.get("attempts", 0) + 1
    g["active_task"] = t["id"] if t else ""
    return t


def apply_updates(g, updates, seen_text, add=None, drop=None):
    """Critic's task updates. 'done' needs evidence quoted from this round's outputs (seen_text); without it the task
    stays attempted. New tasks may be added (the plan adapts); tasks are never deleted, only marked failed/blocked."""
    tasks = g.setdefault("tasks", [])
    by = {t["id"]: t for t in tasks}
    log = []
    for u in updates or []:
        if not isinstance(u, dict) or u.get("id") not in by:
            continue
        t, st, ev = by[u["id"]], str(u.get("status", "")).lower(), str(u.get("evidence") or "").strip()
        if st == "done":
            quote = ev.strip(" \"'`")[:200]
            if quote and len(quote) >= 8 and quote in seen_text:
                t.update(status="done", evidence=quote)
                log.append(f"{t['id']} done")
            else:
                log.append(f"{t['id']} claimed done without evidence found in the outputs: kept as attempted")
        elif st in ("blocked", "failed", "pending"):
            t["status"] = st
            t["evidence"] = ev[:300] or t["evidence"]
            log.append(f"{t['id']} {st}")
    for x in (add or [])[:3]:
        if len(tasks) >= MAX_TASKS or not str((x or {}).get("title") if isinstance(x, dict) else x).strip():
            continue
        nt = make_tasks([x])[0]
        nt["id"] = f"T{max([int(t['id'][1:]) for t in tasks] + [0]) + 1}"
        nt["depends_on"] = [d for d in (x.get("depends_on") or [] if isinstance(x, dict) else []) if d in by]
        tasks.append(nt)
        log.append(f"added {nt['id']} {nt['title'][:60]}")
    for tid in drop or []:
        if tid in by and by[tid]["status"] in ("pending", "active"):
            by[tid]["status"] = "failed"
            by[tid]["evidence"] = "dropped by the critic: no longer useful"
            log.append(f"{tid} dropped")
    return log


def mark_verified(g):
    """A task linked to a check that the app saw pass is verified (and done)."""
    met = {c["id"] for c in g.get("checks") or [] if c.get("status") == "met"}
    for t in g.get("tasks") or []:
        if t.get("check") in met and not t.get("verified"):
            t.update(verified=True, status="done", evidence=t.get("evidence") or f"check {t['check']} passed (run by the app)")


def progress(g):
    """Evidence-based progress: share of checks met; else share of tasks verified or done. Never estimated."""
    checks = g.get("checks") or []
    tasks = g.get("tasks") or []
    out = {"checks_met": sum(c.get("status") == "met" for c in checks), "checks": len(checks),
           "tasks_done": sum(t["status"] == "done" for t in tasks), "tasks_verified": sum(bool(t.get("verified")) for t in tasks),
           "tasks": len(tasks), "by_status": {s: sum(t["status"] == s for t in tasks) for s in STATUSES}}
    out["basis"] = "checks" if checks else "tasks" if tasks else "none"
    out["fraction"] = (out["checks_met"] / len(checks)) if checks else (out["tasks_done"] / len(tasks)) if tasks else None
    return out


# ------------------------------------------------------------------ scores
NUM = r"[-+]?\d+(?:\.\d+)?"


def record_metric(g, value, quote, seen_text, r):
    """Add a score only when the quoted output really contains that number."""
    m = (g.get("template") or {}).get("metric")
    v = _num(value)
    quote = str(quote or "").strip()[:200]
    if not m or v is None or not quote or quote not in seen_text or not any(abs(float(x) - v) < 1e-9 for x in re.findall(NUM, quote)):
        return False
    hist = g.setdefault("metric_history", [])
    hist.append({"round": r, "value": v, "quote": quote, "t": datetime.now().isoformat(timespec="seconds")})
    del hist[:-500]
    vals = [h["value"] for h in hist]
    m["best"] = max(vals) if m["direction"] == "max" else min(vals)
    m["current"] = v
    if m.get("initial") is None:
        m["initial"] = v
    return True


def metric_summary(g):
    m = (g.get("template") or {}).get("metric")
    hist = g.get("metric_history") or []
    if not m:
        return None
    deltas = [round(b["value"] - a["value"], 6) for a, b in zip(hist, hist[1:])]
    return {**m, "history": hist[-200:], "per_round_delta": deltas[-50:],
            "reached": m.get("target") is not None and m.get("best") is not None and
                       (m["best"] >= m["target"] if m["direction"] == "max" else m["best"] <= m["target"])}


# ------------------------------------------------------------------ goal changes (need the user's approval)
def propose_change(g, change, r):
    """The critic may suggest a slight change to the goal (clearer objective, a criterion, a target). It is stored as a
    proposal; the goal itself only changes when the user approves it in the app."""
    if not isinstance(change, dict):
        return None
    new_obj = str(change.get("objective") or "").strip()[:2000]
    add_c = _strs(change.get("add_criteria"), 3)
    tgt = _num(change.get("metric_target"))
    why = str(change.get("why") or "").strip()[:400]
    if not why or not (new_obj or add_c or tgt is not None):
        return None
    if new_obj and new_obj == (g.get("template") or {}).get("objective"):
        new_obj = ""
    p = {"round": r, "objective": new_obj, "add_criteria": add_c, "metric_target": tgt, "why": why,
         "t": datetime.now().isoformat(timespec="seconds")}
    g["pending_change"] = p
    return p


def decide_change(g, accept):
    p = g.pop("pending_change", None)
    if not p:
        return None
    rec = dict(p, decision="accepted" if accept else "rejected", decided=datetime.now().isoformat(timespec="seconds"))
    g.setdefault("goal_changes", []).append(rec)
    if accept:
        t = g.setdefault("template", blank(g.get("goal", "")))
        if p.get("objective"):
            t["objective"] = p["objective"]
            g["goal"] = p["objective"]
        t["success_criteria"] = (t.get("success_criteria") or []) + p.get("add_criteria", [])
        if p.get("metric_target") is not None and t.get("metric"):
            t["metric"]["target"] = p["metric_target"]
    return rec
