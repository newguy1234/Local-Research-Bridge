"""Overnight self-improvement loop, supervised by code (not by the model).

Each round:
 1. Qwen (through the running app, code on, project = this app folder) maps the library, discovers and reads papers
    with paper_reader, saves them to the shared library, picks ONE small change to its own app grounded in what it
    read, implements it and adds a test.
 2. The supervisor checks: protected files untouched (bench_agent.py, improve_loop.py, guard.py, existing test
    asserts), everything compiles, all tests pass.
 3. It restarts the app and runs the benchmark. The change is kept (committed) only if it answers at least as many
    tasks as the current baseline, with no more stuck runs and at most 30% more time; else it is saved as a patch
    and rolled back with git (only this app's own repo).
Papers saved to the library stay either way. Stops at STOP_AT (local time) or after MAX_ROUNDS.
Run: .venv\\Scripts\\pythonw improve_loop.py   (log: data/overnight/improve_log.md)"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_agent  # noqa: E402
import library_graph  # noqa: E402

PY = str(HERE / ".venv" / "Scripts" / "python.exe")
LOG = HERE / "data" / "overnight" / "improve_log.md"
PORT = 8790
import os
STOP_AT = os.environ.get("LOOP_STOP_AT", "07:30")
MAX_ROUNDS = int(os.environ.get("LOOP_ROUNDS", 8))
FOCUS = os.environ.get("LOOP_FOCUS", "")
TIME_FACTOR = float(os.environ.get("LOOP_TIME_FACTOR", 1.3))
PROTECTED = ("bench_agent.py", "improve_loop.py", "guard.py")
ORIGINAL = {}


def log(s):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(s.rstrip() + "\n")
    print(s, flush=True)


def git(*a, check=False):
    r = subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def http(path, body=None, timeout=30):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def restart():
    try:
        http("/api/restart", {})
    except Exception:
        pass
    for _ in range(60):
        time.sleep(2)
        try:
            http("/api/projects")
            return True
        except Exception:
            continue
    # the app did not come back: start it ourselves
    subprocess.Popen([str(HERE / ".venv" / "Scripts" / "pythonw.exe"), str(HERE / "app.py")], cwd=HERE,
                     creationflags=0x00000008 | 0x00000200)
    time.sleep(15)
    return True


def past_rounds():
    if not LOG.exists():
        return ""
    lines = [l for l in LOG.read_text(encoding="utf-8").splitlines() if l.startswith(("- round", "  change:", "  verdict:"))]
    return "\n".join(lines[-24:])


def failures(b):
    return "\n".join(f"- {r['id']}: {'correct' if r['correct'] else 'WRONG'}, {r['seconds']}s, {r['tool_calls']} tool calls"
                     f"{', STUCK' if r['stuck'] else ''}; answer began: {r['answer'][:160]!r}" for r in b["rows"])


PROMPT = """You are improving your own app, Local Research Bridge ({here}), using research papers. Work in this order:
1. library_map (no focus) to see the shared paper library; then library_map with a focus on the area you will work on.
2. discover_papers with 2-3 different queries on what would fix your weakest point below (topics such as: LLM agents
   reading scientific PDFs and tables, tool-use agents, loop/stuck detection, self-verification of numbers and
   citations, retrieval for long documents). Prefer 2024-2026 papers.
3. fetch_pdf the 1-2 most useful ones, read them with paper_reader (outline, then the method/results section,
   figures, find), and save each with library_add: summary and findings only from what you read, tags, and a note
   on how it applies to this app.
4. Choose ONE small, concrete change to the app's code that the paper supports and that should improve the
   benchmark below (accuracy first, then fewer tool calls and less time). Implement it with edit_file
   (read the code first). Add a new test file tests/test_r{round}.py with plain asserts on real inputs, run all
   tests with run_command `.venv\\Scripts\\python.exe tests\\<file>.py` for each file in tests, and fix until they pass.
Rules: do not edit bench_agent.py, improve_loop.py or guard.py; do not weaken or delete existing tests; do not
restart the app (the supervisor will); do not commit (the supervisor decides). Finish with a short report:
paper(s) used (arXiv id), the change (file, function), the test, and the test result. Start that report with
the word REPORT: on its own line.

Current benchmark ({correct}/{n} correct, {seconds}s, {calls} tool calls, {stuck} stuck):
{fails}

{focus}
Earlier rounds (do not repeat a rejected idea):
{past}"""


def protected_ok(base):
    changed = git("diff", "--name-only", base).splitlines() + git("ls-files", "--others", "--exclude-standard").splitlines()
    bad = [f for f in changed if f.replace("\\", "/").split("/")[-1] in PROTECTED]
    removed_asserts = [l for l in git("diff", base, "--", "tests").splitlines() if l.startswith("-") and "assert" in l]
    if bad:
        return False, f"protected files changed: {bad}"
    if removed_asserts:
        return False, f"removed test asserts: {removed_asserts[:3]}"
    return True, ""


def checks():
    py = [str(p) for p in HERE.glob("*.py")]
    r = subprocess.run([PY, "-m", "py_compile", *py], cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        return False, "compile: " + r.stderr[-400:]
    for t in sorted((HERE / "tests").glob("test_*.py")):
        r = subprocess.run([PY, "-W", "ignore", str(t)], cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            return False, f"{t.name} failed: {(r.stdout + r.stderr)[-500:]}"
    return True, ""


def rollback(base):
    """Restore the code to `base` but keep data/ (logs, benchmark results, reports, the knowledge graph) as it is:
    a hard reset used to erase the log lines and result files of rejected rounds."""
    import shutil
    import tempfile
    keep = Path(tempfile.mkdtemp())
    for d in ("overnight", "bench"):
        if (HERE / "data" / d).exists():
            shutil.copytree(HERE / "data" / d, keep / d)
    git("reset", "-q", "--hard", base)
    git("clean", "-fdq", "-e", "data/")
    for d in ("overnight", "bench"):
        if (keep / d).exists():
            shutil.copytree(keep / d, HERE / "data" / d, dirs_exist_ok=True)
    shutil.rmtree(keep, ignore_errors=True)


def round_(n, base_bench):
    base = git("rev-parse", "HEAD")
    prompt = PROMPT.format(here=HERE, round=n, correct=base_bench["correct"], n=base_bench["n"], seconds=base_bench["seconds"],
                           calls=base_bench["tool_calls"], stuck=base_bench["stuck"], fails=failures(base_bench), past=past_rounds() or "none",
                           focus=("FOCUS OF THIS SESSION: " + FOCUS + "\n") if FOCUS else "")
    opts = {"level": "deep", "tools": True, "think": True, "code": True, "approval": "auto", "project": "bridge-app",
            "max_minutes": 75, "unattended": True}
    t0 = time.time()
    r = bench_agent.ask(prompt, PORT, opts, timeout=95 * 60)
    report = r["answer"]
    (HERE / "data" / "overnight" / f"round{n}_report.md").write_text(report, encoding="utf-8")
    log(f"- round {n} ({time.strftime('%H:%M')}): agent ran {round((time.time() - t0) / 60)} min, {r['tool_calls']} tool calls"
        f"{', STUCK/stopped by watchdog' if r['stuck'] else ''}; monitors: {len(r['monitor'])} checks")
    rep_txt = report.rsplit("REPORT:", 1)[-1].strip() if "REPORT:" in report else report.strip()[-600:]
    log("  change: " + rep_txt[:400].replace("\n", " "))
    diff = git("diff", base)
    new_files = git("ls-files", "--others", "--exclude-standard")
    if not diff and not new_files.strip():
        log("  verdict: no code change; nothing to test")
        return base_bench
    ok, why = protected_ok(base)
    if ok:
        ok, why = checks()
    if ok:
        restart()
        b = bench_agent.run(f"round{n}", PORT)
        keep = (b["correct"] >= base_bench["correct"] and b["stuck"] <= base_bench["stuck"]
                and b["seconds"] <= TIME_FACTOR * ORIGINAL["seconds"])  # time vs the first baseline, so slowdowns cannot pile up
        why = (f"benchmark {b['correct']}/{b['n']} vs {base_bench['correct']}/{base_bench['n']}, {b['seconds']}s vs "
               f"{base_bench['seconds']}s (limit {TIME_FACTOR * ORIGINAL['seconds']:.0f}s), stuck {b['stuck']} vs {base_bench['stuck']}")
        if keep:
            git("add", "-A", ".", ":!data/projects.json")
            git("commit", "-qm", f"Round {n} (Qwen, kept by benchmark)\n\n{rep_txt[:1500]}\n\n{why}")
            log(f"  verdict: KEPT ({why})")
            return b
    patch = HERE / "data" / "overnight" / f"rejected_round{n}.patch"
    git("add", "-A", "--intent-to-add", ".", ":!data")
    patch.write_text(git("diff", base, "--", ".", ":!data"), encoding="utf-8")
    git("reset", "-q")  # drop intent-to-add entries
    rollback(base)
    restart()
    log(f"  verdict: ROLLED BACK ({why}); patch saved to {patch.name}")
    return base_bench


def main():
    try:
        http("/api/projects", {"name": "bridge-app", "folder": str(HERE)})
    except Exception as e:
        log(f"could not register the project: {e}")
    log(f"\n## Improvement loop started {time.strftime('%Y-%m-%d %H:%M')}")
    files = sorted((HERE / "data" / "bench").glob("baseline_*.json"), key=lambda p: p.stat().st_mtime)
    base_bench = json.loads(files[-1].read_text(encoding="utf-8")) if files else bench_agent.run("baseline_loop", PORT)
    log(f"baseline: {base_bench['label']} {base_bench['correct']}/{base_bench['n']}, {base_bench['seconds']}s, stuck {base_bench['stuck']}")
    global ORIGINAL
    bl = HERE / "data" / "bench" / os.environ.get("LOOP_BASELINE", "baseline_loop.json")
    ORIGINAL = json.loads(bl.read_text(encoding="utf-8")) if bl.exists() else base_bench
    done = sum(1 for l in LOG.read_text(encoding="utf-8").splitlines() if l.startswith("- round"))
    last = sorted((HERE / "data" / "bench").glob("round*.json"), key=lambda p: p.stat().st_mtime)
    if git("log", "-1", "--format=%s").startswith("Round") and last:
        base_bench = json.loads(last[-1].read_text(encoding="utf-8"))  # continue from the last kept round
    for n in range(done + 1, done + MAX_ROUNDS + 1):
        if STOP_AT and time.strftime("%H:%M") >= STOP_AT and time.strftime("%H:%M") < "12:00":
            break
        try:
            base_bench = round_(n, base_bench)
        except Exception as e:
            log(f"  round {n} error: {type(e).__name__}: {e}; rolling back")
            rollback(git("rev-parse", "HEAD"))
            restart()
        try:
            log("  library: " + library_graph.build())
        except Exception as e:
            log(f"  library graph error: {e}")
    log(f"## Loop finished {time.strftime('%H:%M')}; final benchmark {base_bench['correct']}/{base_bench['n']}")


if __name__ == "__main__":
    main()
