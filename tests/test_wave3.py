"""Wave-3 tests (no GPU): claim-label defaults (i001), summary checker (i006),
bench baseline compare + KV label (i007/i008), Ollama env surface (i008),
improvements list statuses. Run: python tests/test_wave3.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))  # fixtures_sample
sys.argv = ["app.py"]
import app  # noqa: E402
import bench_agent  # noqa: E402


def test_claim_labels_defaults():
    for lvl in ("fast", "lean", "standard"):
        assert not app.claim_labels_wanted({}, app.LEVELS[lvl]), lvl
        assert app.claim_labels_wanted({"claim_labels": True}, app.LEVELS[lvl]), lvl
    for lvl in ("deep", "exhaustive"):
        assert app.claim_labels_wanted({}, app.LEVELS[lvl]), lvl
        assert not app.claim_labels_wanted({"claim_labels": False}, app.LEVELS[lvl]), lvl
    # env overrides the level default, not an explicit per-chat choice
    os.environ["BRIDGE_CLAIM_LABELS"] = "0"
    try:
        assert not app.claim_labels_wanted({}, app.LEVELS["deep"])
        assert app.claim_labels_wanted({"claim_labels": True}, app.LEVELS["deep"])
    finally:
        del os.environ["BRIDGE_CLAIM_LABELS"]
    # and it reaches the system prompt at deep, not at standard
    assert "[proven]" in app.build_system({}, {}, app.LEVELS["deep"])
    assert "[proven]" not in app.build_system({}, {}, app.LEVELS["standard"])
    assert "[proven]" not in app.build_system({"claim_labels": False}, {}, app.LEVELS["deep"])


def test_summary_checker():
    paper = ("Accuracy reached 91.9% on 6,549 repositories, a 3.4x speedup over the "
             "baseline of 340 candidates. The method is described as \"optimal gamma "
             "as a function of alpha\" in Figure 3. Published 2026.")
    summary = ("It reached 91.9% accuracy on 6549 repositories with a 3.4 speedup, "
               "cutting candidates from 340 to 910, and calls it \"optimal gamma as "
               "a function of alpha\". It also claims 94.6% agreement in 2026.")
    r = app.check_summary(summary, paper)
    by = {i["text"]: i["found"] for i in r["items"]}
    assert by["91.9%"] and by["6549"] and by["340"], by          # comma form matches
    assert not by["910"] and not by["94.6%"], by               # invented numbers flagged
    assert any(i["kind"] == "quote" and i["found"] for i in r["items"])
    assert "2026" not in by, "bare years are skipped as noise"
    assert r["checked"] == r["found"] + r["not_found"] and r["checked"] >= 6
    assert "score" in r["note"]  # explicitly not a faithfulness score
    assert app.check_summary("No numbers here.", paper)["checked"] == 0


def test_bench_baseline_and_kv():
    rows = [{"id": "a", "tool_names": ["search_papers", "read_paper"]},
            {"id": "b", "tool_names": ["search_papers"]},
            {"id": "c", "tool_names": []}]
    base = [{"id": "a", "tool_names": ["search_papers", "read_paper"]},
            {"id": "b", "tool_names": ["read_paper"]}]
    changed = bench_agent.compare_tool_sequences(rows, base)
    assert changed == ["b"], changed
    assert rows[0]["tool_sequence_changed"] is False
    assert rows[1]["baseline_tool_names"] == ["read_paper"]
    assert "tool_sequence_changed" not in rows[2]  # not in baseline: unflagged
    label, port, opts = bench_agent.cli(
        ["arm1", "--kv", "q8_0", "--save-baseline", "base.json", "--baseline", "old.json",
         "--level", "deep", "--only", "a,b"])
    assert label == "arm1" and opts["kv"] == "q8_0"
    assert opts["save_baseline"] == "base.json" and opts["baseline"] == "old.json"
    # run() records kv + baseline changes, saves a baseline, sends neither to the app
    real_ask = bench_agent.ask
    bench_agent.ask = lambda q, port, opts, timeout=1500: {
        "answer": "3.4x", "seconds": 1.0, "over_60s": False, "ttft_s": 0.1,
        "tool_calls": 1, "tool_names": ["search_papers"], "stats": [],
        "stuck": False, "monitor": [], "errors": []}
    try:
        with tempfile.TemporaryDirectory() as td:
            bench_agent.OUT = Path(td)
            base_p = Path(td) / "base.json"
            base_p.write_text(json.dumps({"rows": [
                {"id": "specdec_table", "tool_names": ["read_paper"]}]}), encoding="utf-8")
            s = bench_agent.run("t", 8790, {"only": ["specdec_table"], "kv": "q8_0",
                                            "baseline": str(base_p),
                                            "save_baseline": str(Path(td) / "new.json")})
            assert s["kv"] == "q8_0" and s["baseline_changed"] == ["specdec_table"], s
            assert "kv" not in s["options"]
            saved = json.loads((Path(td) / "new.json").read_text(encoding="utf-8"))
            assert saved["rows"][0]["tool_names"] == ["search_papers"] and saved["kv"] == "q8_0"
            try:
                bench_agent.run("t", 8790, {"only": ["specdec_table"], "kv": "q4_0"})
                raise AssertionError("bad --kv accepted")
            except ValueError:
                pass
    finally:
        bench_agent.ask = real_ask


def test_ollama_env_surface():
    info = app.ollama_env_info()
    assert info["recommended"] == {"OLLAMA_FLASH_ATTENTION": "1",
                                   "OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_NUM_PARALLEL": "1"}
    assert len(info["powershell"]) == 3 and all("SetEnvironmentVariable" in x for x in info["powershell"])
    assert info["verified_active"] is False  # never claim q8_0 is on without proof


def test_improvements_statuses():
    from fixtures_sample import improvements_items  # i085: sample on clean copies
    items = improvements_items(app.HERE)
    for iid in ("i001", "i002", "i003", "i004", "i005", "i006", "i007", "i009", "i010", "i011"):
        assert items[iid]["status"] == "done", (iid, items[iid]["status"])
    assert items["i008"]["status"] == "in progress"  # support done, activation pending
    assert all(items[i]["status"] in app.IMPROVE_STATUSES for i in items)
    assert all(items[f"i{n:03d}"]["note"] for n in range(1, 9)), "wave items carry notes"


def test_ctx_grow_room():
    # Glimmer loaded at 8192 never grew: size_vram under-reported the footprint, so
    # free + size_vram < need_mb and every level stayed at 8192 (seen live 2026-12-21).
    real_get, real_free = app.get, app.free_gpu_mb
    app.get = lambda path: {"models": [{"name": "muse-glimmer-1.5:latest", "size": 19_000_000_000}]}
    app.free_gpu_mb = lambda: 4300
    try:
        room = app.ctx_grow_room("muse-glimmer-1.5:latest", {"size_vram": 14_000_000_000})
        assert room > 4300 + 19_000_000_000 / 2**20 - 1, room
        assert room > app.need_mb("muse-glimmer-1.5:latest", 32768, size=19_000_000_000 / 2**20), room
    finally:
        app.get, app.free_gpu_mb = real_get, real_free


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"== wave3: {len(tests)}/{len(tests)} PASS")
