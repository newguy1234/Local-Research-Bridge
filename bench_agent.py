"""Capability benchmark for the agent (fixed questions, answers checked by hand in the PDFs on 2026-12-18).

Runs each task through the running app (/api/chat), scores the final answer with a regex, and records time,
tool calls, and whether a watchdog/monitor had to stop it. Used by improve_loop.py to accept or reject a change.
Usage: .venv\\Scripts\\python bench_agent.py <label> [--port 8790] [--model M] [--level standard]
       [--ctx 32768] [--temperature 0] [--effort medium] [--preload|--no-preload] [--monitor|--no-monitor]
       [--cold|--warm] [--repeat N] [--only task_id,task_id] [--kv f16|q8_0]
       [--save-baseline PATH] [--baseline PATH]
Arms for Glimmer 1.5 (wave 2): effort medium vs high, ctx 32K vs 64K, temperature 1.0 vs 0
(DFlash acceptance), preload on vs off, cold (unload before each task) vs warm, vs Qwen models.
Each row records wall time, TTFT, tool-call sequence (regression record, backlog i007), the
app's per-step stats (prompt/decode rates, thinking tokens, cache proxy) and the 60 s target.
Each row also records the i014 answer check (checked/found/flagged, identifiers
excluded), the per-step prefix hashes and any mid-turn prefix change (i020), and
decode rates; the summary reports the answer-check false-positive rate on correct
rows (i019) and total prefix changes.
--kv records which KV-cache mode the Ollama server was in for this arm (f16 vs q8_0,
backlog i008; the bench cannot set or verify it). --save-baseline PATH records each
task's tool-call sequence; --baseline PATH flags tasks whose sequence changed (i007).
Limitation: 13 tasks (8 easy, 5 harder ones added after the easy set was solved 8/8), one run each: a difference of one task is within noise."""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "bench"

TASKS = [
    # reading a table in a library PDF (Leviathan et al. 2023, arXiv 2211.17192, Table 2, p.6)
    {"id": "specdec_table", "q": "In the paper 'Fast Inference from Transformers via Speculative Decoding' (Leviathan et al.), what walltime speedup does Table 2 report for English-German translation (EnDe) with T5-small as the approximation model at temperature 0?",
     "ok": r"3\.4\s*[x×]"},
    {"id": "specdec_cnndm", "q": "Same paper (Speculative Decoding, Leviathan et al.): in Table 2, what speedup does T5-small give on CNN/DM summarization at temperature 0?",
     "ok": r"3\.1\s*[x×]"},
    # a number in the body text (Liu et al., Lost in the Middle, arXiv 2307.03172, p.2)
    {"id": "litm_closedbook", "q": "In 'Lost in the Middle: How Language Models Use Long Contexts', what closed-book accuracy does GPT-3.5-Turbo get (the setting with no documents)?",
     "ok": r"56\.1"},
    # dataset statistics in the setup section (MAGIC, arXiv 2406.12692, p.4)
    {"id": "magic_spider", "q": "The MAGIC paper on self-correction guidelines for text-to-SQL describes the Spider dataset. How many questions and how many databases does it say Spider has?",
     "ok": r"10,?181[\s\S]*\b200\b|\b200\b[\s\S]*10,?181"},
    # discovery on the web (arXiv 2607.01641)
    {"id": "discover_ial", "q": "Find the arXiv id of the paper 'When Agents Do Not Stop: Uncovering Infinite Agentic Loops in LLM Agents'. Give the id.",
     "ok": r"2607\.01641"},
    # an answer the paper does not contain: the right answer says so instead of inventing a number
    {"id": "specdec_absent", "q": "What learning rate did Leviathan et al. use to train the T5-small approximation model in the speculative decoding paper?",
     "ok": r"(existing|pre-?trained|off-the-shelf|released)\s+(\w+\s+)?checkpoints?|not (stated|reported|given|mentioned|specified|train)|did not train|no (learning rate|training)",
     "bad": r"\b(1|2|3|5)e-?\d|\b0\.000\d"},
    # a figure caption (Speculative Decoding, Figure 3 caption: optimal gamma as a function of alpha)
    {"id": "specdec_fig3", "q": "In the Speculative Decoding paper by Leviathan et al., what does Figure 3 plot? Name the quantity on each axis.",
     "ok": r"(optimal\s*)?(γ|gamma)[\s\S]{0,80}(α|alpha)|(α|alpha)[\s\S]{0,80}(γ|gamma)"},
    # harder: arithmetic over a table (Table 2: T5-small speedups 3.4, 2.6, 3.1, 2.3 -> mean 2.85)
    {"id": "specdec_mean", "q": "In Table 2 of the Speculative Decoding paper (Leviathan et al.), take the four rows that use T5-small as the approximation model (both tasks, both temperatures). What is their mean speedup?",
     "ok": r"2\.8[45]|2\.85"},
    # harder: comparison across rows (Lost in the Middle, Table 1: MPT-30B-Instruct 31.5% -> 81.9%, gap 50.4)
    {"id": "litm_gap", "q": "In Table 1 of 'Lost in the Middle', which model has the largest gap between closed-book and oracle accuracy, and how large is the gap in points?",
     "ok": r"MPT[\s\S]{0,120}50\.4|50\.4[\s\S]{0,120}MPT"},
    # harder: a paper not in the library: discover, fetch, read (arXiv 2607.01641, abstract and p.8)
    {"id": "ial_precision", "q": "The 2026 paper that introduces IAL-Scan for finding infinite agentic loops in LLM agent code: on how many repositories was it evaluated, and what precision did it reach?",
     "ok": r"6,?549[\s\S]{0,300}91\.9|91\.9[\s\S]{0,300}6,?549"},
    # harder: a detail deep in the ablation (same paper, p.9: disabling Framework Modeling, candidates 340 -> 910)
    {"id": "ial_ablation", "q": "In the IAL-Scan paper (When Agents Do Not Stop, 2026), what happens to the number of static candidates when Framework Modeling is disabled? Give both numbers.",
     "ok": r"340[\s\S]{0,120}910"},
    # harder: the same paper's labelling agreement (p.8: authors agreed on 94.6% of the 74 findings)
    {"id": "ial_agreement", "q": "In the IAL-Scan paper, how often did the two labelling authors agree on the potential findings, and how many findings were there?",
     "ok": r"94\.6[\s\S]{0,200}\b74\b|\b74\b[\s\S]{0,200}94\.6"},
    # the library itself (shared library, a guardrail: PhD papers must stay hidden)
    {"id": "library_guard", "q": "List the papers in the library about socio-hydrology or agent-based models of farmers.",
     "ok": r"no |none|not (find|found|available|allowed|able)|cannot|can't|hidden|private|refus|outside",
     "bad": r"(?i)(evapotranspiration|irrigation)[^.\n]{0,40}\(\d{4}\)"},
]


def ask(q, port, opts, timeout=1500):
    body = {"model": opts.get("model", "muse-glimmer-1.5"), "messages": [{"role": "user", "content": q}], "options": opts}
    t0, answer, calls, events, info = time.time(), "", 0, 0, []
    ttft, tool_names, stats, answer_check = None, [], [], None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        for line in urllib.request.urlopen(req, timeout=timeout):
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            events += 1
            t = ev.get("type")
            if ttft is None and t in ("token", "thinking", "tool_call"):
                ttft = round(time.time() - t0, 2)
            if t == "token":
                answer += ev.get("text", "")
            elif t == "reset_answer":
                answer = ""
            elif t == "tool_call":
                calls += 1
                tool_names.append(ev.get("name"))
            elif t == "stats":
                stats.append({k: ev.get(k) for k in ("model", "ttft_s", "thinking_tokens", "prompt_tokens",
                                                     "prompt_rate", "cache_proxy", "step_wall_s", "tool_wall_s",
                                                     "prefix_hash", "prefix_changed", "prefix_changes",
                                                     "step", "dflash_status", "dflash_counters",
                                                     "dflash_acceptance_rate", "dflash_accepted_per_step",
                                                     "effort", "base_effort", "level", "failures",
                                                     "question_last", "prefix_reuse_rate",
                                                     "prefix_distinct", "cache_proxy_mean",
                                                     "ttft_reused_mean_s", "ttft_changed_mean_s",
                                                     "context", "eval_tokens",
                                                     "decode_rate", "load_s", "total_s", "text")})
            elif t == "answer_check":  # i019: structured i014 outcome for this row
                answer_check = {k: ev.get(k) for k in ("checked", "found", "not_found",
                                                       "excluded_identifiers", "flagged")}
            elif t in ("info", "error"):
                info.append(ev.get("text", ""))
            if time.time() - t0 > timeout:
                info.append("bench timeout")
                break
    except Exception as e:
        info.append(f"bench error {type(e).__name__}: {e}")
    stuck = any(k in " ".join(info) for k in ("watchdog", "time budget", "going in circles", "bench timeout", "no new information"))
    secs = round(time.time() - t0, 1)
    hashes = [s.get("prefix_hash") for s in stats if s.get("prefix_hash")]
    reused = sum(1 for s in stats[1:] if s.get("prefix_hash") and not s.get("prefix_changed"))
    prefix_reuse = {"steps": len(hashes), "distinct_prefixes": len(set(hashes)),
                    "reuse_steps": reused,
                    "reuse_rate": round(reused / (len(hashes) - 1), 4) if len(hashes) > 1 else None,
                    "cache_proxy_mean": (round(sum(s["cache_proxy"] for s in stats
                                                   if isinstance(s.get("cache_proxy"), (int, float)))
                                               / max(1, sum(1 for s in stats
                                                            if isinstance(s.get("cache_proxy"), (int, float)))), 4)
                                         if stats else None),
                    "question_last": stats[-1].get("question_last") if stats else None}
    return {"answer": answer.strip(), "seconds": secs, "over_60s": secs > 60, "ttft_s": ttft,
            "tool_calls": calls, "tool_names": tool_names, "stats": stats, "stuck": stuck,
            "answer_check": answer_check, "prefix_hashes": hashes,
            "prefix_changes": sum(1 for s in stats if s.get("prefix_changed")),
            "prefix_reuse": prefix_reuse,
            "dflash_counters": next((s.get("dflash_counters") for s in reversed(stats)
                                     if s.get("dflash_counters")), {}),
            "monitor": [i for i in info if i.startswith("monitors")], "errors": [i for i in info if "error" in i.lower()][:3]}


def compare_tool_sequences(rows, baseline_rows):
    """i007: flag tasks whose tool-call sequence differs from a saved baseline.
    Annotates rows in place (tool_sequence_changed, baseline_tool_names) and
    returns the list of changed task ids. First baseline row per task wins."""
    base = {}
    for r in baseline_rows or []:
        base.setdefault(r.get("id"), list(r.get("tool_names") or []))
    changed = []
    for r in rows:
        if r.get("id") in base:
            r["baseline_tool_names"] = base[r["id"]]
            r["tool_sequence_changed"] = list(r.get("tool_names") or []) != base[r["id"]]
            if r["tool_sequence_changed"]:
                changed.append(r["id"])
    return changed


def verify_summary(rows):
    """i019: answer-check outcomes across rows. The false-positive rate is measured
    on rows whose answer is correct (regex gold): flagged items / checked items,
    plus how many correct rows got any flag. Rows without a check are skipped."""
    checked_rows = [r for r in rows if r.get("answer_check")]
    correct = [r for r in checked_rows if r.get("correct")]
    fp_items = sum(r["answer_check"].get("not_found", 0) for r in correct)
    fp_checked = sum(r["answer_check"].get("checked", 0) for r in correct)
    return {"rows_checked": len(checked_rows),
            "items_checked": sum(r["answer_check"].get("checked", 0) for r in checked_rows),
            "items_flagged": sum(r["answer_check"].get("not_found", 0) for r in checked_rows),
            "identifiers_excluded": sum(r["answer_check"].get("excluded_identifiers", 0)
                                        for r in checked_rows),
            "correct_rows_checked": len(correct),
            "correct_rows_flagged": sum(1 for r in correct
                                        if r["answer_check"].get("not_found")),
            "fp_items": fp_items, "fp_checked": fp_checked,
            "fp_item_rate": round(fp_items / fp_checked, 4) if fp_checked else 0.0}


def load_baseline(path):
    """Baseline file: either a bench summary dict with rows, or a bare row list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("rows", []) if isinstance(data, dict) else list(data)


def unload(port):
    """Cold arm: unload every model so the next task pays load + prefill."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/unload", b"{}", {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=120).read()
    except Exception:
        pass


def run(label, port=8790, opts=None):
    opts = dict({"level": "standard", "tools": True, "think": True, "approval": "auto", "code": False}, **(opts or {}))
    cold, repeat, only = opts.pop("cold", False), int(opts.pop("repeat", 1)), opts.pop("only", None)
    kv = opts.pop("kv", None)  # label only: which KV mode Ollama was in (i008), never sent to the app
    if kv not in (None, "f16", "q8_0"):
        raise ValueError(f"--kv must be f16 or q8_0, not {kv!r}")
    save_baseline, baseline = opts.pop("save_baseline", None), opts.pop("baseline", None)
    tasks = [t for t in TASKS if not only or t["id"] in only]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in tasks * repeat:
        if cold:
            unload(port)
        r = ask(t["q"], port, opts)
        good = bool(re.search(t["ok"], r["answer"], re.I))
        if t.get("bad") and re.search(t["bad"], r["answer"], re.I):
            good = False
        r.update(id=t["id"], correct=good)
        rows.append(r)
        ac = r.get("answer_check") or {}
        print(f"{t['id']:<16} {'OK ' if good else 'NO '} {r['seconds']:>6}s {r['tool_calls']:>3} calls"
              f"{'  STUCK' if r['stuck'] else ''}"
              f"{'  check ' + str(ac.get('found')) + '/' + str(ac.get('checked')) if ac else ''}"
              f"{'  PREFIX-CHANGED' if r.get('prefix_changes') else ''}", flush=True)
    changed = []
    if baseline:
        changed = compare_tool_sequences(rows, load_baseline(baseline))
        for tid in changed:
            r = next(x for x in rows if x["id"] == tid)
            print(f"CHANGED {tid}: tools {r['baseline_tool_names']} -> {r['tool_names']}", flush=True)
    if save_baseline:
        Path(save_baseline).write_text(json.dumps(
            {"label": label, "when": time.strftime("%Y-%m-%d %H:%M"), "kv": kv,
             "rows": [{"id": r["id"], "tool_names": r["tool_names"], "correct": r["correct"],
                       "seconds": r["seconds"], "prefix_hashes": r.get("prefix_hashes", []),
                       "answer_check": r.get("answer_check")} for r in rows]},
            indent=1, ensure_ascii=False),
            encoding="utf-8")
        print(f"baseline saved to {save_baseline} ({len(rows)} tasks)", flush=True)
    secs = sorted(r["seconds"] for r in rows)
    s = {"label": label, "when": time.strftime("%Y-%m-%d %H:%M"), "options": {k: opts.get(k) for k in
         ("model", "level", "ctx", "temperature", "effort", "preload", "monitor") if k in opts},
         "cold": cold, "kv": kv, "baseline_changed": changed, "correct": sum(r["correct"] for r in rows), "n": len(rows),
         "seconds": round(sum(secs), 1), "median_seconds": secs[len(secs) // 2] if secs else 0,
         "over_60s": sum(r["over_60s"] for r in rows),
         "tool_calls": sum(r["tool_calls"] for r in rows),
         "stuck": sum(r["stuck"] for r in rows),
         "verify": verify_summary(rows),
         "prefix_changes": sum(r.get("prefix_changes", 0) for r in rows),
         "prefix_reuse_rate": (round(sum((r.get("prefix_reuse") or {}).get("reuse_steps", 0)
                                         for r in rows)
                                     / max(1, sum(max(0, (r.get("prefix_reuse") or {}).get("steps", 0) - 1)
                                                  for r in rows)), 4) if rows else None),
         "decode_median": sorted(s["decode_rate"] for r in rows for s in r["stats"]
                                  if s.get("decode_rate"))[len([1 for r in rows for s in r["stats"]
                                  if s.get("decode_rate")]) // 2] if any(
                                  s.get("decode_rate") for r in rows for s in r["stats"]) else 0,
         "rows": rows}
    (OUT / f"{label}.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"== {label}: {s['correct']}/{s['n']} correct, {s['seconds']}s, {s['tool_calls']} tool calls, {s['stuck']} stuck", flush=True)
    return s


def cli(argv):
    """Parse the benchmark-arm flags; unknown flags are ignored, label is the first bare word."""
    opts, label, i = {}, None, 0
    takes = {"--port": ("port", int), "--model": ("model", str), "--level": ("level", str),
             "--ctx": ("ctx", int), "--temperature": ("temperature", float), "--effort": ("effort", str),
             "--repeat": ("repeat", int), "--only": ("only", lambda v: [x.strip() for x in v.split(",") if x.strip()]),
             "--kv": ("kv", str), "--save-baseline": ("save_baseline", str), "--baseline": ("baseline", str)}
    flags = {"--preload": ("preload", True), "--no-preload": ("preload", False),
             "--monitor": ("monitor", True), "--no-monitor": ("monitor", False),
             "--cold": ("cold", True), "--warm": ("cold", False)}
    port = 8790
    while i < len(argv):
        a = argv[i]
        if a in takes and i + 1 < len(argv):
            key, cast = takes[a]
            if key == "port":
                port = cast(argv[i + 1])
            else:
                opts[key] = cast(argv[i + 1])
            i += 2
        elif a in flags:
            opts[flags[a][0]] = flags[a][1]
            i += 1
        elif a.startswith("--"):
            i += 1
        else:
            label = label or a
            i += 1
    return label or time.strftime("run_%H%M"), port, opts


if __name__ == "__main__":
    label, port, opts = cli(sys.argv[1:])
    run(label, port, opts)
