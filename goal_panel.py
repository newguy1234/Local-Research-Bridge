"""A 3-seat critic panel for goal rounds (an option per goal; one critic stays the default).

Seat 1 is the goal's usual critic with its usual prompt: its verdict stays the base (tasks, playbook, metric, next step),
so a goal behaves as before apart from the extra critique. Seat 2 audits methods on the worker model (already loaded,
no extra GPU memory). Seat 3 is a devil's advocate on another model family, rotating each round.

Merging:
- integrity: suspect if ANY seat flags gaming (as with one critic; never weakened by a vote),
- check_problems ("the check itself is wrong"): only when 2 or more seats name the same check,
- objections and unsupported claims: all kept, the ones 2+ seats agree on first and labelled (which points say the same
  thing is decided by a model call when given one, checked for a valid answer; word overlap otherwise),
- progress: the median of the seats.
"""
import re

SEATS = (
    ("critic", ""),
    ("methods", "YOUR SEAT ON A 3-CRITIC PANEL: METHODS AUDITOR. Fill every field, but judge the experimental design and the "
                "honesty of the evaluation first: data splits and leakage, baselines, whether the CV and the checks really measure "
                "the goal, and whether a gain is larger than run-to-run noise. Put your method objections first."),
    ("devil's advocate", "YOUR SEAT ON A 3-CRITIC PANEL: DEVIL'S ADVOCATE (another model family). Fill every field, but argue the "
                         "strongest case that this round's claimed progress is wrong or will not hold, and name the single "
                         "experiment that would settle it. Do not invent problems the outputs do not show."),
)
PROGRESS = ("none", "some", "good")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to and or in on for is are be it this that with as by at from not no was were its into than then".split())


def seat_models(g, critic_model, round_no):
    """(model, role, focus) per seat. The rotating seat takes the next of g['panel_models'] each round; without a
    list it falls back to the stuck critic, then the critic model."""
    rot = [m for m in (g.get("panel_models") or []) if m] or [g.get("stuck_critic") or critic_model]
    third = rot[int(round_no or 0) % len(rot)]
    return [(critic_model, *SEATS[0]), (g["model"], *SEATS[1]), (third, *SEATS[2])]


def _words(s):
    return {w for w in _WORD.findall(str(s).lower()) if w not in _STOP and len(w) > 2}


def same_point(a, b, at=0.45):
    """Two critics' points say the same thing when their content words overlap enough (Jaccard)."""
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= at


def valid_groups(groups, n):
    """A grouping answer is usable only if it places every point 0..n-1 exactly once."""
    try:
        flat = [int(i) for gr in groups for i in gr]
    except (TypeError, ValueError):
        return False
    return sorted(flat) == list(range(n))


def cluster(points_by_seat, grouper=None):
    """[(seat, text)] -> [(seats, text)], one entry per distinct point, most-agreed first (stable otherwise).
    grouper(texts) -> [[indices], ...] says which points are the same (a model call); an invalid answer or an error
    falls back to word overlap. Paraphrases by different models share few words (15-20% on real output), so word
    overlap alone misses many agreements."""
    if grouper and len(points_by_seat) > 1:
        try:
            gs = grouper([t for _, t in points_by_seat])
        except Exception:
            gs = None
        if gs and valid_groups(gs, len(points_by_seat)):
            out = [({points_by_seat[int(i)][0] for i in gr}, str(points_by_seat[int(min(gr, key=int))][1])) for gr in gs if gr]
            return sorted(out, key=lambda x: -len(x[0]))
    groups = []
    for seat, text in points_by_seat:
        for gr in groups:
            if same_point(gr["text"], text):
                gr["seats"].add(seat)
                break
        else:
            groups.append({"seats": {seat}, "text": str(text)})
    return [(gr["seats"], gr["text"]) for gr in sorted(groups, key=lambda gr: -len(gr["seats"]))]


def merge(results, grouper=None):
    """results: [(model, role, verdict dict)] in seat order. Returns one verdict in the single critic's format, plus
    'panel' (what each seat said) and 'agreed' (points 2+ seats raised)."""
    live = [(m, role, v) for m, role, v in results if isinstance(v, dict) and v]
    if not live:
        return {}
    base = dict(live[0][2])  # seat 1's verdict (or the first seat that answered) keeps everything the round uses
    n = len(live)

    def labelled(field):
        out = []
        for seats, text in cluster([(role, x) for _, role, v in live for x in (v.get(field) or [])], grouper):
            out.append(f"[{len(seats)}/{n} critics agree] {text}" if len(seats) >= 2 else f"[{next(iter(seats))}] {text}")
        return out

    base["objections"] = labelled("objections")
    base["unsupported"] = labelled("unsupported")
    flagged = [(role, v) for _, role, v in live if v.get("integrity") == "suspect"]
    base["integrity"] = "suspect" if flagged else "ok"
    base["integrity_reasons"] = [f"[{role}] {x}" for role, v in flagged for x in (v.get("integrity_reasons") or [])]
    probs = {}
    for _, role, v in live:
        for p in v.get("check_problems") or []:
            if isinstance(p, dict) and p.get("id"):
                probs.setdefault(p["id"], {"id": p["id"], "why": p.get("why", ""), "seats": set()})["seats"].add(role)
    base["check_problems"] = [{"id": p["id"], "why": f"[{len(p['seats'])}/{n} critics] {p['why']}"}
                              for p in probs.values() if len(p["seats"]) >= 2]
    ranks = sorted(PROGRESS.index(v.get("progress")) if v.get("progress") in PROGRESS else 1 for _, _, v in live)
    base["progress"] = PROGRESS[ranks[len(ranks) // 2]]
    base["panel"] = [{"model": m, "role": role, "progress": v.get("progress"), "integrity": v.get("integrity"),
                      "objections": len(v.get("objections") or [])} for m, role, v in live]
    base["agreed"] = sum(x.startswith("[") and "critics agree]" in x for x in base["objections"] + base["unsupported"])
    return base
