"""Wave-2 tests (fake Ollama, no GPU): prefix stability, preload policy, checkpoint compaction,
observability stats, warm-up context, switch policy, tool caps/validation, temperature override,
benchmark-arm parsing. Run: python tests/test_wave2.py"""
import copy
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = ["app.py"]
import app  # noqa: E402
import bench_agent  # noqa: E402


class Fake:
    def __init__(self, lines):
        self.lines = [json.dumps(x).encode() + b"\n" for x in lines]

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


DONE = {"done": True, "prompt_eval_count": 100, "prompt_eval_duration": 1_000_000_000,
        "eval_count": 10, "eval_duration": 1_000_000_000, "load_duration": 0,
        "total_duration": 2_000_000_000}


def stub_chat(fake):
    real = (app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx, app.free_gpu_mb)
    app.ollama_open = fake
    app.place_wait = lambda *a, **k: True
    app.on_gpu = lambda m: False
    app.max_fit_ctx = lambda m: 131072
    app.free_gpu_mb = lambda: 24 * 1024
    app.get = lambda p: {"models": [{"name": "muse-glimmer-1.5:latest", "size": 19_000_000_000}]} \
        if p == "/api/tags" else {"models": []}
    return real


def unstub(real):
    app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx, app.free_gpu_mb = real


def run_chat(opts, content="test question"):
    events = []
    app.chat({"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": content}],
              "options": dict({"monitor": False}, **opts)}, events.append)
    return events


def test_prefix_stability():
    real = app.memory.prompt_block
    app.memory.prompt_block = lambda query="": f"memory about {query}"
    try:
        sk = {"zeta": {"description": "z", "body": "Z"}, "alpha": {"description": "a", "body": "A"}}
        a = app.build_system({"_question": "cats", "skills": ["zeta", "alpha"]}, sk, app.LEVELS["standard"])
        b = app.build_system({"_question": "dogs", "skills": ["alpha", "zeta"]}, sk, app.LEVELS["standard"])
        assert a.split(app.PREFIX_TAIL)[0] == b.split(app.PREFIX_TAIL)[0], "static prefix must be identical"
        assert "memory about cats" in a.split(app.PREFIX_TAIL)[1]
        assert a.index("- alpha") < a.index("- zeta"), "skills menu sorted"
        assert app.build_system({"claim_labels": True}, {}, app.LEVELS["standard"]).count("[proven]") == 1
    finally:
        app.memory.prompt_block = real


def test_tools_identical_across_steps():
    seen, n = [], {"v": 0}

    def fake(req, timeout=None):
        seen.append(req)
        n["v"] += 1
        if n["v"] == 1:
            return Fake([{"message": {"content": "", "tool_calls": [
                {"function": {"name": "search_papers", "arguments": {"query": "x"}}}]}}, DONE])
        return Fake([{"message": {"content": "ok"}}, DONE])

    real, real_tool = stub_chat(fake), app.run_tool
    app.run_tool = lambda name, args, opts: "result"
    try:
        run_chat({"tools": True, "preload": False, "level": "standard"})
    finally:
        unstub(real)
        app.run_tool = real_tool
    assert len(seen) == 2
    assert seen[0]["tools"] == seen[1]["tools"] and seen[0]["tools"], "tool set fixed for the turn"
    names = [t["function"]["name"] for t in seen[0]["tools"]]
    assert len(names) == len(set(names)), "no duplicate tools"
    dup = app.canonical_tools(seen[0]["tools"] + seen[0]["tools"][:2])
    assert [t["function"]["name"] for t in dup] == names


def test_preload_policy():
    assert app.preload_wanted({}, "lean", app.LEVELS["lean"]) is True
    assert app.preload_wanted({}, "fast", app.LEVELS["fast"]) is True
    assert app.preload_wanted({}, "standard", app.LEVELS["standard"]) is False
    assert app.preload_wanted({}, "deep", app.LEVELS["deep"]) is False
    assert app.preload_wanted({"preload": True}, "standard", app.LEVELS["standard"]) is True
    assert app.preload_wanted({"preload": False}, "lean", app.LEVELS["lean"]) is False
    seen = []
    real, real_lean = stub_chat(lambda req, timeout=None: seen.append(req) or
                                Fake([{"message": {"content": "ok"}}, DONE])), app.lean_context
    app.lean_context = lambda q, opts: "SOURCES-TEXT"
    try:
        for level, opts, want in (("lean", {}, True), ("standard", {}, False),
                                  ("standard", {"preload": True}, True)):
            seen.clear()
            run_chat(dict({"tools": False, "level": level}, **opts))
            msgs = seen[0]["messages"]
            user = next(m for m in msgs if m["role"] == "user")
            assert ("SOURCES-TEXT" in user["content"]) is want, (level, opts, msgs)
            assert [m["role"] for m in msgs].count("system") == 1, "no system message inserted mid-history"
            assert user["content"].startswith("test question")
    finally:
        unstub(real)
        app.lean_context = real_lean


def test_checkpoint_compaction():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first question"}]
    for i in range(12):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search_papers", "arguments": {"query": str(i)}}}]})
        msgs.append({"role": "tool", "tool_name": "search_papers", "content": f"result {i} " + "x" * 4000})
    msgs.append({"role": "user", "content": "THE CURRENT QUESTION"})
    before = app.est_tokens(msgs)
    app.fit_history(msgs, 8192)
    assert app.est_tokens(msgs) < before
    assert any(m["content"].startswith(app.CHECKPOINT_MARK) for m in msgs)
    assert msgs[-1]["content"] == "THE CURRENT QUESTION", "current question never dropped"
    tools = [m for m in msgs if m["role"] == "tool"]
    assert all(m["content"].startswith(app.CHECKPOINT_STUB) for m in tools[:-4]), "old results checkpointed"
    assert all(not m["content"].startswith(app.CHECKPOINT_STUB) for m in tools[-4:]), "last 4 kept whole"
    snapshot = copy.deepcopy(msgs)
    app.fit_history(msgs, 8192)
    assert msgs == snapshot, "compaction is idempotent: no repeated mutation"
    os.environ["BRIDGE_COMPACT"] = "0"
    try:
        fresh = copy.deepcopy(snapshot)
        for m in fresh:
            if m["role"] == "tool":
                m["content"] = "y" * 4000
        assert app.checkpoint_compact(fresh, 8192) is False, "opt-out honoured"
    finally:
        del os.environ["BRIDGE_COMPACT"]


def test_stats_fields():
    def fake(req, timeout=None):
        return Fake([{"message": {"thinking": "thinking hard here"}},
                     {"message": {"content": "ok"}}, DONE])

    real = stub_chat(fake)
    try:
        events = run_chat({"tools": False, "preload": False, "level": "standard"})
    finally:
        unstub(real)
    st = next(e for e in events if e["type"] == "stats")
    for k in ("ttft_s", "thinking_tokens", "prompt_rate", "cache_proxy", "step_wall_s", "tool_wall_s", "model"):
        assert k in st, k
    assert st["model"].startswith("muse-glimmer-1.5"), st  # resolved to the installed :latest name
    assert st["thinking_tokens"] > 0, st  # i084: restored (was commented out mid-line)
    assert st["prompt_rate"] == 100.0, st  # 100 prompt tokens in 1 s (DONE fixture)
    assert "wrote 10 tokens at" in st["text"] and "ttft" in st["text"], "UI text format kept, fields appended"


def test_switch_policy():
    assert app.should_switch({"_remaining_min": 10}, "muse-glimmer-1.5", "it repeated the same call 4 times")
    assert not app.should_switch({"_remaining_min": 1}, "muse-glimmer-1.5", "it repeated the same call 4 times")
    assert app.should_switch({"_remaining_min": 1}, "muse-glimmer-1.5", "it stopped responding")
    real = (app.next_model, app.place_wait, app.unload_all, app.max_fit_ctx, app.free_gpu_mb, app.get)
    app.place_wait = lambda *a, **k: True
    app.unload_all = lambda keep=None: None
    app.max_fit_ctx = lambda m: 131072
    app.free_gpu_mb = lambda: 24 * 1024  # i050: fake machine, not the real card/Ollama
    app.get = lambda p: {"models": [{"name": "qwen3:8b"}, {"name": "qwen3.8:27b"}]}
    try:
        app.next_model = lambda c, t, o: "qwen3:8b"
        msgs = []
        assert app.switch_model("muse-glimmer-1.5", ["muse-glimmer-1.5"], "repeated", msgs,
                                lambda e: None, {"level": "standard"}) is None, "no routine drop to an 8B"
        assert app.switch_model("muse-glimmer-1.5", ["muse-glimmer-1.5"], "it went silent", msgs,
                                lambda e: None, {"level": "standard"})[0] == "qwen3:8b", "silence may switch"
        app.next_model = lambda c, t, o: "qwen3.8:27b"
        assert app.switch_model("muse-glimmer-1.5", ["muse-glimmer-1.5"], "repeated", msgs,
                                lambda e: None, {"level": "fast"}) is None, "fast never switches by default"
        assert app.switch_model("muse-glimmer-1.5", ["muse-glimmer-1.5"], "repeated", msgs,
                                lambda e: None, {"level": "standard"})[0] == "qwen3.8:27b"
    finally:
        (app.next_model, app.place_wait, app.unload_all, app.max_fit_ctx,
         app.free_gpu_mb, app.get) = real


def test_temperature_override():
    assert app.sampling_options("muse-glimmer-1.5", {})["temperature"] == 1.0
    assert app.sampling_options("muse-glimmer-1.5", {"temperature": 0})["temperature"] == 0.0
    assert app.sampling_options("qwen3.8:27b", {}) == {}
    seen = []
    real = stub_chat(lambda req, timeout=None: seen.append(req) or Fake([{"message": {"content": "ok"}}, DONE]))
    try:
        run_chat({"tools": False, "preload": False, "level": "standard", "temperature": 0})
    finally:
        unstub(real)
    assert seen[0]["options"]["temperature"] == 0.0 and seen[0]["options"]["top_k"] == 64


def test_warm_context():
    real = (app.get, app.max_fit_ctx, app.need_mb, app.gpu_room, app.free_gpu_mb, app.unload_all,
            app.urllib.request.urlopen, app.warm_prefill)
    calls, prefilled = [], []
    app.max_fit_ctx = lambda m: 131072
    app.need_mb = lambda m, c, size=None: 1000
    app.gpu_room = lambda m: 24 * 1024
    app.free_gpu_mb = lambda: 24 * 1024
    app.unload_all = lambda keep=None: None
    app.warm_prefill = lambda m, c: prefilled.append((m, c)) or True
    app.urllib.request.urlopen = lambda req, timeout=None: calls.append(json.loads(req.data)) or io.BytesIO(b"{}")
    try:
        assert app.warm_target_ctx("muse-glimmer-1.5", "auto", "deep") == 65536
        assert app.warm_target_ctx("muse-glimmer-1.5", "auto", "standard") == 32768
        assert app.warm_target_ctx("muse-glimmer-1.5", 8192, "deep") == 8192
        app.get = lambda p: {"models": [{"name": "muse-glimmer-1.5", "context_length": 16384}]}
        app._warm("muse-glimmer-1.5", "auto", "standard")  # loaded small: reload at the level size
        assert calls and calls[-1]["options"]["num_ctx"] == 32768, calls
        assert not prefilled, "prefill is opt-in, default off"
        app.get = lambda p: {"models": [{"name": "muse-glimmer-1.5", "context_length": 32768}]}
        n = len(calls)
        app._warm("muse-glimmer-1.5", "auto", "standard")
        assert len(calls) == n, "already loaded at the right context: no reload"
        os.environ["BRIDGE_WARM_PREFILL"] = "1"
        app.get = lambda p: {"models": []}
        app._warm("muse-glimmer-1.5", "auto", "lean")
        assert prefilled == [("muse-glimmer-1.5", 16384)]
    finally:
        os.environ.pop("BRIDGE_WARM_PREFILL", None)
        (app.get, app.max_fit_ctx, app.need_mb, app.gpu_room, app.free_gpu_mb, app.unload_all,
         app.urllib.request.urlopen, app.warm_prefill) = real


def test_tool_caps_and_validation():
    assert app.tool_call_cap("search_papers", {}, "standard") == 16
    assert app.tool_call_cap("search_papers", {"tool_cap": 0}, "standard") == 0
    assert app.tool_call_cap("search_papers", {}, "exhaustive") == 32
    tools = app.canonical_tools(app.BUILTIN)
    assert app.validate_tool_args("search_papers", {"query": "x"}, tools) == ""
    assert "missing required" in app.validate_tool_args("search_papers", {}, tools)
    assert "must be an integer" in app.validate_tool_args("search_papers", {"query": "x", "k": "many"}, tools)
    assert app.validate_tool_args("no_such_tool", {}, tools) == ""


def test_bench_arms():
    label, port, opts = bench_agent.cli(["arm1", "--temperature", "0", "--ctx", "65536", "--cold",
                                         "--level", "deep", "--effort", "high", "--no-preload",
                                         "--only", "specdec_table,litm_gap"])
    assert label == "arm1" and opts == {"temperature": 0.0, "ctx": 65536, "cold": True,
                                        "level": "deep", "effort": "high", "preload": False,
                                        "only": ["specdec_table", "litm_gap"]}
    lines = [json.dumps(e).encode() + b"\n" for e in (
        {"type": "tool_call", "name": "search_papers"},
        {"type": "stats", "model": "muse-glimmer-1.5", "ttft_s": 0.5, "thinking_tokens": 9,
         "prompt_tokens": 100, "prompt_rate": 500.0, "cache_proxy": 0.5,
         "step_wall_s": 1.0, "tool_wall_s": 0.2, "text": "read 100 tokens"},
        {"type": "token", "text": "3.4x"})]
    real = bench_agent.urllib.request.urlopen
    bench_agent.urllib.request.urlopen = lambda req, timeout=None: iter(lines)
    try:
        r = bench_agent.ask("q", 8790, {"model": "muse-glimmer-1.5", "temperature": 0})
    finally:
        bench_agent.urllib.request.urlopen = real
    assert r["tool_names"] == ["search_papers"] and r["ttft_s"] is not None
    assert r["stats"][0]["cache_proxy"] == 0.5 and r["over_60s"] is False


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all wave2 tests passed")
