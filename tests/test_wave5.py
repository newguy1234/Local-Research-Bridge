"""Wave-5 tests (no GPU): i018 DFlash status honesty, i019 answer-check FP rate +
log, i020 per-step prefix hash, i021 visible approvals, i022 identifier exclusion.
Run: python tests/test_wave5.py"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).parent))  # fixtures_sample
sys.argv = ["app.py"]
import app  # noqa: E402
import bench_agent  # noqa: E402
from test_wave4 import run_chat, done  # noqa: E402


def test_i022_identifiers_excluded():
    src = "Table 2 reports 3.4x and 3.1x speedups."
    r = app.verify_answer(
        "EnDe 3.4x, CNN/DM 3.1x [arxiv:2211.17192], doi:10.48550/arXiv.2211.17192, "
        "https://arxiv.org/abs/2211.17192, hep-th/9901001, arXiv:2307.03172v3", src)
    assert r["checked"] == 2 and r["not_found"] == 0 and r["footer"] == "", r
    assert r["excluded_identifiers"] >= 5, r
    # not identifiers: invalid month stays checkable and flags when absent
    clean, excluded = app.strip_identifiers("value 2213.12345 and 2211.17192")
    assert "2213.12345" in clean and excluded == ["2211.17192"], (clean, excluded)
    r = app.verify_answer("value 2213.12345", src)
    assert r["not_found"] == 1, r
    # an identifier in the source cannot verify a coincidental bare number claim
    r = app.check_summary("speedup 2211.17192", "arXiv:2211.17192")
    assert r["checked"] == 0 and r["excluded_identifiers"] == 1, r


def test_i019_calibration_and_tuning():
    cal = app.verify_calibration()
    assert cal["fp_items"] == 0 and cal["correct_rows_flagged"] == 0, cal
    assert cal["wrong_rows_flagged"] == cal["wrong_rows"] == 3, cal
    # rounding / percent / arithmetic-cue recognition, with how=
    r = app.verify_answer("Accuracy 91.9%, mean 2.85, gap 50.4 points, 58.5%",
                          "91.87% ; 3.4 2.6 3.1 2.3 ; 31.5 81.9 ; 0.585")
    assert r["not_found"] == 0, r
    hows = {i["text"]: i["how"] for i in r["items"]}
    assert hows["91.9%"] in ("rounding", "percent"), hows
    # no arithmetic cue -> invented sum still flags (cue gate)
    r = app.verify_answer("The value is 6.0 exactly.", "values 3.4 and 2.6")
    assert r["not_found"] == 1, r
    # log + stats aggregate (counts only)
    with tempfile.TemporaryDirectory() as td:
        log = str(Path(td) / "verify.jsonl")
        os.environ["BRIDGE_VERIFY_LOG"] = log
        try:
            assert app.record_verify(app.verify_answer("3.4x and 94.6%", "3.4x"),
                                     {}, "m", "standard")
            st = app.verify_stats()
        finally:
            del os.environ["BRIDGE_VERIFY_LOG"]
        assert st["log"]["answers"] == 1 and st["log"]["flagged"] == 1, st
        assert st["calibration"]["fp_item_rate"] == 0.0, st
    # bench-side FP summary on correct rows only
    rows = [{"correct": True, "answer_check": {"checked": 4, "not_found": 1,
                                               "excluded_identifiers": 2}},
            {"correct": False, "answer_check": {"checked": 2, "not_found": 2,
                                                "excluded_identifiers": 0}},
            {"correct": True, "answer_check": None}]
    s = bench_agent.verify_summary(rows)
    assert s["fp_items"] == 1 and s["fp_checked"] == 4 and s["fp_item_rate"] == 0.25, s
    assert s["correct_rows_flagged"] == 1 and s["identifiers_excluded"] == 2, s


def test_i020_prefix_per_step():
    s = app.build_system({}, {}, app.LEVELS["standard"])
    tools = app.canonical_tools(app.BUILTIN)
    state, changed = app.prefix_step_state(None, s, tools, "muse-glimmer-1.5:latest")
    assert not changed
    state2, changed = app.prefix_step_state(state, s, tools, "muse-glimmer-1.5:latest")
    assert not changed and state2 == state
    _, changed = app.prefix_step_state(state, s, [], "muse-glimmer-1.5:latest")
    assert changed  # finishing step drops tools
    _, changed = app.prefix_step_state(state, s, tools, "qwen3.8:27b")
    assert changed  # model switch
    # live in chat: tool step then finishing answer; stats carry step + hash each time
    call = [{"function": {"name": "search_papers", "arguments": {"query": "x"}}}]
    real_tool = app.cached_tool_call
    app.cached_tool_call = lambda n, a, o, c: "speedup 3.4x"
    os.environ["BRIDGE_VERIFY_LOG"] = "off"
    try:
        final, events, _ = run_chat([[done(calls=call)], [done("3.4x [arxiv:2211.17192]")]])
    finally:
        app.cached_tool_call = real_tool
        del os.environ["BRIDGE_VERIFY_LOG"]
    stats = [e for e in events if e["type"] == "stats"]
    assert [e["step"] for e in stats] == [0, 1], stats
    assert all(e["prefix_hash"] for e in stats) and stats[0]["prefix_hash"] == stats[1]["prefix_hash"]
    assert not any(e["prefix_changed"] for e in stats), stats
    assert "[UNVERIFIED" not in final, final  # i022 live: citation id not flagged
    ac = next(e for e in events if e["type"] == "answer_check")
    assert ac["checked"] == 1 and ac["not_found"] == 0 and ac["excluded_identifiers"] == 1, ac


def test_i021_approvals_visible_and_timeout():
    events = []
    # timeout: announced, declined, no longer pending
    t0 = time.time()
    assert app.ask_approval(events.append, "command", "echo hi", timeout_s=0.2) is False
    assert time.time() - t0 < 5
    approve = next(e for e in events if e["type"] == "approve")
    assert approve["timeout_s"] == 0.2 and "paused, not hung" in approve["waiting"], approve
    assert any("approval timed out" in e.get("text", "") for e in events), events
    assert app.pending_approvals() == []
    # pending is listable while waiting, resolve works, double-resolve is False
    result = {}
    th = threading.Thread(target=lambda: result.update(
        ok=app.ask_approval(events.append, "edit", "diff here", timeout_s=30)))
    th.start()
    for _ in range(100):
        if app.pending_approvals():
            break
        time.sleep(0.02)
    pending = app.pending_approvals()
    assert len(pending) == 1 and pending[0]["kind"] == "edit", pending
    assert pending[0]["waiting_s"] >= 0 and pending[0]["timeout_s"] == 30
    assert app.resolve_approval(pending[0]["id"], True)
    th.join(5)
    assert result["ok"] is True and app.pending_approvals() == []
    assert not app.resolve_approval(pending[0]["id"], True)
    # UI surface: sticky banner, badge, poll, waiting label
    html = (Path(app.HERE) / "index.html").read_text(encoding="utf-8")
    for needle in ('id="approveBanner"', 'id="apBadge"', "/api/approvals",
                   "Waiting for your approval", "paused, not hung", "apPoll",
                   "approval waiting"):
        assert needle in html, needle


def test_i018_dflash_honesty():
    def fetch_no_evidence(path, payload=None):
        if path == "/api/version":
            return {"version": "0.40.25"}
        if path == "/api/ps":
            return {"models": [{"name": "muse-glimmer-1.5:latest",
                                "context_length": 32768, "size_vram": 19_000_000_000}]}
        return {"details": {"family": "glimmer", "parameter_size": "30B"},
                "model_info": {"general.architecture": "glimmer"}}
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_no_evidence, log_text="")
    assert r["status"] == "no_evidence" and not r["verified_active"], r
    assert "not verified" in r["label"], r

    log = ("spec common_specu: statistics draft-dflash2: #calls(b,g,a) = 23 2677 2677, "
           "#gen drafts = 2677, #acc drafts = 2090, #gen tokens = 9000\n")
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_no_evidence, log_text=log)
    assert r["status"] == "verified" and r["verified_active"] is True, r
    assert abs(r["acceptance_rate"] - 2090 / 2677) < 0.001, r

    def fetch_license(path, payload=None):
        if path == "/api/show":
            return {"details": {"family": "glimmer"},
                    "license": "Apache License: acceptance of terms"}
        return fetch_no_evidence(path, payload)
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_license, log_text="")
    assert r["status"] == "no_evidence", r  # license wording is not drafter evidence

    def fetch_bundled(path, payload=None):
        if path == "/api/show":
            return {"details": {"family": "glimmer"},
                    "model_info": {"glimmer.drafter": "dflash-2 bundled"}}
        return fetch_no_evidence(path, payload)
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_bundled, log_text="")
    assert r["status"] == "bundled_not_verified" and not r["verified_active"], r

    def fetch_active(path, payload=None):
        if path == "/api/ps":
            return {"models": [{"name": "muse-glimmer-1.5:latest", "context_length": 32768,
                                "speculative": {"drafter": "dflash-2", "acceptance_rate": 0.7}}]}
        return fetch_no_evidence(path, payload)
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_active, log_text="")
    assert r["status"] == "verified" and r["verified_active"], r

    def fetch_down(path, payload=None):
        raise OSError("connection refused")
    r = app.dflash_status("muse-glimmer-1.5:latest", fetch=fetch_down, log_text="")
    assert r["status"] == "unreachable" and not r["verified_active"], r
    html = (Path(app.HERE) / "index.html").read_text(encoding="utf-8")
    assert "/api/dflash" in html and "DFlash-2 speculative decoding" in html
    assert "/api/verify_stats" in html


def test_improvements_statuses_wave5():
    from fixtures_sample import improvements_items  # i085: sample on clean copies
    items = improvements_items(app.HERE)
    for iid in ("i018", "i019", "i020", "i021", "i022"):
        assert items[iid]["status"] == "done", (iid, items[iid]["status"])
        assert items[iid]["note"], iid
    assert items["i008"]["status"] in ("in progress", "done")
    assert all(items[i]["status"] in app.IMPROVE_STATUSES for i in items)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"== wave5: {len(tests)}/{len(tests)} PASS")
