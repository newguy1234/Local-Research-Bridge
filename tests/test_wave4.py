"""Wave-4 tests (no GPU): i013 effort step-down, i014 answer verification,
i015 VRAM admission, i016 prefix hash, i017 truncation hints / min-reads escape /
thinking-only cap / ATEM tool-call repair. Run: python tests/test_wave4.py"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))  # fixtures_sample
sys.argv = ["app.py"]
import app  # noqa: E402


class Fake:
    def __init__(self, lines):
        self.lines = [json.dumps(x).encode() + b"\n" for x in lines]

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


def done(content="", thinking="", calls=None):
    m = {"content": content}
    if thinking:
        m["thinking"] = thinking
    if calls:
        m["tool_calls"] = calls
    return {"message": m, "done": True, "prompt_eval_count": 10, "prompt_eval_duration": 10**8,
            "eval_count": 5, "eval_duration": 10**8, "load_duration": 0, "total_duration": 2 * 10**8}


def run_chat(script, opts=None, level="standard"):
    """chat() against a scripted fake Ollama; returns (final, events, requests)."""
    seen, events = [], []
    real = (app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx,
            app.free_gpu_mb, app.installed_models, app.vram_admission)
    try:
        def fake(req, timeout=None):
            seen.append(req)
            return Fake(script.pop(0))
        app.ollama_open = fake
        app.place_wait = lambda *a, **k: True
        app.on_gpu = lambda m: True
        app.max_fit_ctx = lambda m: 131072
        app.free_gpu_mb = lambda: 24 * 1024
        app.installed_models = lambda: ["muse-glimmer-1.5:latest"]
        app.get = lambda p: {"models": [{"name": "muse-glimmer-1.5:latest",
                                         "size": 19_000_000_000, "context_length": 32768,
                                         "size_vram": 19_000_000_000}]}
        app.vram_admission = lambda *a, **k: {"ok": True, "action": "load", "message": "ok"}
        o = {"tools": True, "monitor": False, "preload": False, "level": level,
             "approval": "auto", "code": False}
        o.update(opts or {})
        final = app.chat({"model": "muse-glimmer-1.5",
                          "messages": [{"role": "user", "content": "test question"}],
                          "options": o}, events.append)
        return final, events, seen
    finally:
        (app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx,
         app.free_gpu_mb, app.installed_models, app.vram_admission) = real


def test_i013_step_down():
    assert app.effort_step_down("high", 1) == "high"       # one failure: retry as-is
    assert app.effort_step_down("high", 2) == "medium"     # repeated: one notch down
    assert app.effort_step_down("xhigh", 5) == "high"
    assert app.effort_step_down("low", 9) == "low"         # floor
    assert app.effort_step_down(True, 2) is False          # boolean models
    assert app.effort_step_down(False, 2) is False
    assert app.effort_step_down(None, 2) is None
    assert app.effort_step_down("high", 2, {"effort_step_down": False}) == "high"
    os.environ["BRIDGE_EFFORT_STEP_DOWN"] = "0"
    try:
        assert app.effort_step_down("high", 2) == "high"
    finally:
        del os.environ["BRIDGE_EFFORT_STEP_DOWN"]


def test_i014_verify_answer():
    src = "Table 2 reports a 3.4x speedup and 91.9% accuracy on 6,549 repositories."
    r = app.verify_answer("It gives 3.4x and 91.9% on 6549 repositories.", src)
    assert r["checked"] == 3 and r["not_found"] == 0 and r["footer"] == "", r
    r = app.verify_answer("It gives 3.4x and 94.6% agreement.", src)
    assert r["not_found"] == 1 and "[UNVERIFIED" in r["footer"] and "94.6%" in r["footer"], r
    assert app.verify_answer("3.4x", "") is None                       # nothing to check against
    assert app.verify_answer("no numbers", src) is None
    assert app.verify_answer("94.6%", src, {"verify_answer": False}) is None
    # live in chat: a tool result is the corpus, invented number gets flagged in the answer
    call = [{"function": {"name": "search_papers", "arguments": {"query": "x"}}}]
    real_tool = app.cached_tool_call
    app.cached_tool_call = lambda n, a, o, c: "speedup 3.4x in Table 2"
    try:
        final, events, _ = run_chat([[done(calls=call)], [done("The speedup is 3.4x, accuracy 94.6%.")]])
    finally:
        app.cached_tool_call = real_tool
    assert "[UNVERIFIED" in final and "94.6%" in final, final
    assert any("answer check:" in e.get("text", "") for e in events if e["type"] == "info")


def test_i015_admission():
    a = app.vram_admission("m", 32768, free_mb=20000, room_mb=22000, need=19000)
    assert a["ok"] and a["action"] == "load", a
    a = app.vram_admission("m", 32768, free_mb=4000, room_mb=22000, need=19000)
    assert a["ok"] and a["action"] == "unload_ours", a
    a = app.vram_admission("m", 131072, free_mb=4000, room_mb=22000, need=30000)
    assert not a["ok"] and a["action"] == "refuse" and "lower the context" in a["message"], a
    a = app.vram_admission("m", 32768, "gpu", free_mb=4000, room_mb=10000, need=19000)
    assert not a["ok"] and a["action"] == "wait", a
    a = app.vram_admission("m", 32768, "cpu", free_mb=0, room_mb=0, need=19000)
    assert a["ok"] and a["action"] == "cpu", a
    a = app.vram_admission("m", 32768, free_mb=0, room_mb=0, need=19000, loaded=True)
    assert a["ok"] and a["action"] == "load", a
    unload, msg = app.gpu_job_admission(2000)
    assert unload and "unloading the chat model" in msg
    unload, _ = app.gpu_job_admission(20000)
    assert not unload
    unload, _ = app.gpu_job_admission(2000, min_mb=1000)
    assert not unload


def test_i016_prefix_hash():
    s1 = app.build_system({}, {}, app.LEVELS["standard"])
    s2 = app.build_system({"_question": "something else entirely"}, {}, app.LEVELS["standard"])
    tools = app.canonical_tools(app.BUILTIN)
    assert app.prefix_hash(s1, tools) == app.prefix_hash(s2, tools)  # per-question tail excluded
    assert app.prefix_hash(s1, tools) != app.prefix_hash(s1, tools + app.CODE_TOOLS)
    assert len(app.prefix_hash(s1, tools)) == 12
    # and it reaches the stats event + text
    _, events, _ = run_chat([[done("ok")]], opts={"tools": False})
    st = next(e for e in events if e["type"] == "stats")
    assert st["prefix_hash"] and f"prefix {st['prefix_hash']}" in st["text"], st
    assert st["context"] == 32768 and st["decode_rate"] > 0 and "eval_tokens" in st


def test_i017_truncation_and_repair():
    big = "x" * 50000
    out = app.truncate_tool_result("read_file", {"path": "app.py", "start": 1, "lines": 200}, big, 6000)
    assert len(out) <= 6000 and "start=201" in out and "outline=true" in out, out[-300:]
    out = app.truncate_tool_result("read_paper", {"id": "p", "page_start": 1, "pages": 12}, big, 6000)
    assert "page_start=13" in out
    assert app.truncate_tool_result("read_file", {}, "short", 6000) == "short"
    tool, msg = app.tool_error_repair("parse Glimmer call to read_file: missing ATEM function_calls wrapper")
    assert tool == "read_file" and "did not parse" in msg, msg
    tool, _ = app.tool_error_repair('invalid arguments in call to tool "kg_add": repair failed')
    assert tool == "kg_add"
    assert app.tool_error_repair("model not found") is None
    assert app.tool_error_repair("CUDA out of memory") is None


def test_i017_atem_repair_in_chat():
    # the live failure: Ollama stream error, chat must repair-retry, not die
    call = [{"function": {"name": "read_file", "arguments": {"path": "app.py"}}}]
    real_tool = app.cached_tool_call
    app.cached_tool_call = lambda n, a, o, c: "file contents here"
    try:
        final, events, seen = run_chat([
            [{"error": "parse Glimmer call to read_file: missing ATEM function_calls wrapper"}],
            [done(calls=call)],
            [done("read it, all good")],
        ], opts={"verify_answer": False})
    finally:
        app.cached_tool_call = real_tool
    assert "all good" in final, final
    assert any("malformed call to read_file" in e.get("text", "") for e in events if e["type"] == "info")
    repair = [m for m in seen[1]["messages"] if "did not parse" in str(m.get("content"))]
    assert repair, seen[1]["messages"]


def test_i017_thinking_only_and_min_reads_escape():
    # thinking-only steps are capped: caveat answer, no loop
    final, events, seen = run_chat([[done(thinking="hmm")], [done(thinking="hmm")],
                                    [done(thinking="hmm")]], opts={"tools": False})
    assert "kept thinking" in final and len(seen) == 3, (final, len(seen))
    # deep min-reads: model answers without reading; nudges cap at 2, then caveat
    final, events, seen = run_chat([[done("answer one")], [done("answer two")],
                                    [done("answer three")]],
                                   level="deep", opts={"verify_answer": False})
    assert "answer three" in final and "read 0 of the 3 sources" in final, final
    nudges = [e for e in events if e["type"] == "info" and "sources read" in e.get("text", "")]
    assert len(nudges) == 2, nudges


def test_improvements_statuses_wave4():
    from fixtures_sample import improvements_items  # i085: sample on clean copies
    items = improvements_items(app.HERE)
    for iid in ("i013", "i014", "i015", "i016", "i017"):
        assert items[iid]["status"] == "done", (iid, items[iid]["status"])
        assert items[iid]["note"], iid
    assert items["i008"]["status"] in ("in progress", "done")
    assert all(items[i]["status"] in app.IMPROVE_STATUSES for i in items)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"== wave4: {len(tests)}/{len(tests)} PASS")
