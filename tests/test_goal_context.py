"""Per-round context sizing for goal runs: grow when a round fills its context or trims history, shrink after two
quiet rounds, only to sizes that fit, never above the model's maximum."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goal_context as gc


def test_grows_when_full_or_trimmed():
    assert gc.after_round({}, 32768, 0.85, False)["ctx"] == 65536
    assert gc.after_round({}, 32768, 0.40, True)["ctx"] == 65536  # trimmed history grows it even at modest use
    assert gc.after_round({}, 131072, 0.95, False)["ctx"] == 131072  # never above MAX_CTX


def test_holds_in_the_middle():
    s = gc.after_round({}, 32768, 0.60, False)
    assert s["ctx"] == 32768 and s["low"] == 0


def test_shrinks_only_after_two_quiet_rounds():
    s = gc.after_round({}, 65536, 0.20, False)
    assert s["ctx"] == 65536 and s["low"] == 1  # one quiet round: no reload yet
    s = gc.after_round(s, 65536, 0.60, False)
    assert s["low"] == 0  # a busy round in between resets the count
    s = gc.after_round(gc.after_round(s, 65536, 0.20, False), 65536, 0.10, False)
    assert s["ctx"] == 32768 and s["low"] == 0
    assert gc.after_round({"low": 1}, 16384, 0.05, False)["ctx"] == 16384  # never planned below MIN_CTX


def test_choose_fits_and_caps():
    assert gc.choose(None, lambda c: True) is None
    assert gc.choose(65536, lambda c: True) == 65536
    assert gc.choose(65536, lambda c: c <= 32768) == 32768  # halved until it fits the GPU
    assert gc.choose(131072, lambda c: True, model_max=40960) == 40960  # the model's own maximum
    assert gc.choose(65536, lambda c: False) is None  # nothing fits: leave it to the app's auto sizing


def test_no_ctx_keeps_state():
    assert gc.after_round({"ctx": 32768, "low": 1}, 0, 0.9, True) == {"ctx": 32768, "low": 1}


def test_load_save_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "ctx.json"
        assert gc.load(p) == {}
        gc.save(p, {"m:1b": {"ctx": 65536, "low": 0}})
        assert gc.load(p)["m:1b"]["ctx"] == 65536


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
