"""Goal-run recovery: errors are classified, retries are bounded, a retry changes the request, crashes are seen."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goal_recovery as r


def test_classify():
    assert r.classify(RuntimeError("Ollama said: {\"error\":\"model 'qwen3:8b' not found\"}")) == "model_missing"
    assert r.classify(RuntimeError("no user query found in messages")) == "context_overflow"
    assert r.classify(OSError("<urlopen error [Errno 61] Connection refused>")) == "ollama_unreachable"
    assert r.classify(TimeoutError("timed out")) == "timeout"
    assert r.classify(ValueError("something odd")) == "other"


def test_bounded_and_blocks():
    g = {"round": 3}
    acts = [r.on_error(g, RuntimeError("no user query found in messages"))[0] for _ in range(3)]
    assert acts == ["retry", "retry", "block"], acts
    assert r.ctx_scale(g) == 0.125, r.ctx_scale(g)  # each retry was smaller: 1/2, 1/4, 1/8
    r.on_success(g)
    assert r.ctx_scale(g) == 0.25 and g["recovery"]["streak"] == 0


def test_model_missing_blocks_at_once():
    g = {}
    assert r.on_error(g, RuntimeError("model 'x:1b' not found"))[0] == "block"


def test_different_errors_reset_streak():
    g = {}
    r.on_error(g, ValueError("a")); r.on_error(g, ValueError("a"))
    assert r.on_error(g, KeyError("totally different"))[0] == "retry"


def test_same_error_with_other_numbers_counts_as_same():
    g = {}
    r.on_error(g, ValueError("failed at step 12 in /tmp/x.py")); r.on_error(g, ValueError("failed at step 99 in /tmp/y.py"))
    assert r.on_error(g, ValueError("failed at step 7 in /a/b.py"))[0] == "block"


def test_fit_prompt_keeps_head_and_tail():
    est = lambda s: len(s) / 4
    text = "BRIEF " + "x" * 40000 + " NEWEST"
    out = r.fit_prompt(text, 2000, est)
    assert est(out) <= 2000 and out.startswith("BRIEF") and out.endswith("NEWEST") and "cut from the middle" in out
    assert r.fit_prompt("short", 2000, est) == "short"


def test_crash_checkpoint():
    d = tempfile.mkdtemp()
    r.begin(d, {"round": 4}, "round")
    assert r.crashed(d) is None  # this process is alive and owns it
    p = Path(d) / "checkpoint.json"
    p.write_text(p.read_text().replace(str(os.getpid()), "999999"))
    assert r.crashed(d)["round"] == 4
    r.end(d)
    assert r.crashed(d) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
