"""Tests for Muse Glimmer 1.5 as the default model (fake Ollama, no GPU needed):
1. default/alt models and resolve_model fallback before Glimmer is installed;
2. reasoning effort per level (low/medium/high/xhigh), per-step downgrade, boolean models unchanged;
3. request JSON carries effort string, Meta sampling, level context and 2h keep-alive;
4. an effort string Ollama rejects retries as boolean think, not xhigh-by-default;
5. KV estimate for Glimmer's 13/52 full-attention layers fits a 24 GB card at 32K/64K/128K with headroom;
6. per-run cache for identical read-only tool calls (errors and non-read-only tools never cached)."""
import io
import json
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = ["app.py"]
import app  # noqa: E402


class Fake:
    def __init__(self, lines):
        self.lines = [json.dumps(x).encode() + b"\n" for x in lines]

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


def test_default_and_fallback():
    assert app.DEFAULT_MODEL == "muse-glimmer-1.5"
    assert app.ALT_MODELS[0] == "muse-glimmer-1.5" and "qwen3.8:27b" in app.ALT_MODELS
    assert app.is_glimmer("muse-glimmer-1.5:30b-nvfp4") and not app.is_glimmer("muse-glimmer")
    real = app.installed_models
    try:
        app.installed_models = lambda: ["qwen3.8:27b"]
        assert app.resolve_model("muse-glimmer-1.5") == "qwen3.8:27b"  # works before install finishes
        app.installed_models = lambda: ["muse-glimmer-1.5:latest"]
        # installed name wins: /api/ps lists it as :latest, so GPU placement finds the loaded copy
        assert app.resolve_model("muse-glimmer-1.5") == "muse-glimmer-1.5:latest"
    finally:
        app.installed_models = real


def test_effort_mapping():
    g = "muse-glimmer-1.5"
    assert [app.level_effort(l, g, {}) for l in ("fast", "lean", "standard", "deep", "exhaustive")] == \
        ["low", "low", "medium", "high", "xhigh"]
    assert app.level_effort("standard", g, {"effort": "high"}) == "high"
    # other models keep the old boolean behaviour
    assert app.level_effort("fast", "qwen3.8:27b", {}) is False
    assert app.level_effort("standard", "qwen3.8:27b", {"think": True}) is True
    assert app.level_effort("deep", "qwen3.8:27b", {}) is True
    # per-step: full effort to plan/finish, one notch lower for routine tool steps
    assert app.step_effort("medium", 0, False) == "medium"
    assert app.step_effort("medium", 3, False) == "low"
    assert app.step_effort("xhigh", 3, False) == "high"
    assert app.step_effort("high", 3, True) == "high"
    assert app.step_effort(False, 3, False) is False
    assert [app.level_ctx(l) for l in ("fast", "standard", "deep", "exhaustive")] == [16384, 32768, 65536, 131072]
    assert app.tool_char_budget({}, "standard") == 6000 and app.tool_char_budget({"tool_chars": 123}, "deep") == 123
    assert app.glimmer_sampling(g) == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert app.glimmer_sampling("qwen3.8:27b") == {}


def test_request_json():
    seen = []
    real = (app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx, app.free_gpu_mb)
    try:
        def fake(req, timeout=None):
            seen.append(req)
            return Fake([{"message": {"content": "ok"}, "done": True, "prompt_eval_count": 1,
                          "prompt_eval_duration": 1, "eval_count": 1, "eval_duration": 1,
                          "load_duration": 0, "total_duration": 1}])
        app.ollama_open = fake
        app.place_wait = lambda *a, **k: True
        app.on_gpu = lambda m: False
        app.max_fit_ctx = lambda m: 131072
        app.free_gpu_mb = lambda: 24 * 1024  # RTX 5090 Mobile, 24 GB
        app.get = lambda p: {"models": [{"name": "muse-glimmer-1.5:latest", "size": 19_000_000_000}]} if p == "/api/tags" else {"models": []}
        for level, effort, ctx in (("fast", "low", 16384), ("standard", "medium", 32768), ("deep", "high", 65536)):
            seen.clear()
            app.chat({"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": "test"}],
                      "options": {"tools": False, "monitor": False, "preload": False, "level": level, "think": False}},
                     lambda ev: None)
            req = seen[0]
            assert req["think"] == effort, (level, req)
            assert req["options"]["num_ctx"] == ctx, (level, req)
            assert req["options"]["temperature"] == 1.0 and req["options"]["top_k"] == 64
            assert req["keep_alive"] == "2h"
    finally:
        app.ollama_open, app.place_wait, app.on_gpu, app.get, app.max_fit_ctx, app.free_gpu_mb = real


def test_effort_rejection_retries_boolean():
    calls = []
    real_open = app.urllib.request.urlopen
    app.NO_EFFORT.discard("muse-glimmer-1.5")
    try:
        def fake_open(req, timeout=None):
            calls.append(json.loads(req.data))
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b'{"error":"think level not supported"}'))
            return io.BytesIO(b"{}")
        app.urllib.request.urlopen = fake_open
        app.ollama_open({"model": "muse-glimmer-1.5", "messages": [], "think": "medium"})
        assert [c.get("think") for c in calls] == ["medium", True], calls
    finally:
        app.urllib.request.urlopen = real_open
        app.NO_EFFORT.discard("muse-glimmer-1.5")


def test_kv_fits_24gb():
    app._KV.pop("muse-glimmer-1.5", None)
    real_open = app.urllib.request.urlopen
    try:
        info = {"general.architecture": "muse_glimmer", "muse_glimmer.block_count": 52,
                "muse_glimmer.attention.head_count": 32, "muse_glimmer.attention.head_count_kv": 2,
                "muse_glimmer.attention.key_length": 128, "muse_glimmer.attention.value_length": 128,
                "muse_glimmer.embedding_length": 4096}
        app.urllib.request.urlopen = lambda req, timeout=None: io.BytesIO(json.dumps({"model_info": info}).encode())
        per = app.kv_mb_per_token("muse-glimmer-1.5")
        assert per < 0.02, per  # 13/52 layers, not the flat 0.12
        size_mib = 19_000_000_000 / 2**20  # the 19 GB Ollama pull (weights + vision + drafter)
        for ctx in (32768, 65536, 131072):
            need = app.need_mb("muse-glimmer-1.5", ctx, size_mib)
            assert need < 24 * 1024 - 2048, (ctx, need)  # fits 24 GB with >2 GB headroom for runtime buffers
    finally:
        app.urllib.request.urlopen = real_open
        app._KV.pop("muse-glimmer-1.5", None)


def test_tool_cache():
    calls = {"n": 0}

    def runner(name, args, opts):
        calls["n"] += 1
        return "Tool error: nope" if args.get("bad") else f"result {calls['n']}"

    cache = {}
    a = app.cached_tool_call("search_papers", {"query": "x"}, {}, cache, runner)
    b = app.cached_tool_call("search_papers", {"query": "x"}, {}, cache, runner)
    assert calls["n"] == 1 and b.startswith("[cached result") and a in b
    app.cached_tool_call("search_papers", {"query": "x", "bad": 1}, {}, cache, runner)
    app.cached_tool_call("search_papers", {"query": "x", "bad": 1}, {}, cache, runner)
    assert calls["n"] == 3  # errors are not cached
    app.cached_tool_call("write_file", {"path": "x"}, {}, cache, runner)
    app.cached_tool_call("write_file", {"path": "x"}, {}, cache, runner)
    assert calls["n"] == 5  # non-read-only tools are never cached


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all glimmer tests passed")
