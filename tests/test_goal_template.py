"""Goal template, task board, evidence-only scores and approved goal changes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goal_template as gt


def test_template_normalize_and_gaps():
    t = gt.normalize({"objective": "x", "metric": {"name": "accuracy", "direction": "max", "target": "0.9"}}, "x", 2)
    assert t["metric"]["target"] == 0.9 and t["budget"]["hours"] == 2
    assert any("success criteria" in m for m in gt.missing(t))
    assert gt.normalize("garbage", "goal text")["objective"] == "goal text"


def test_board_dependencies_and_priority():
    ts = gt.make_tasks([{"title": "a", "impact": 2}, {"title": "b", "depends_on": [1], "impact": 5},
                        {"title": "c", "impact": 4}, {"title": "d", "depends_on": [4]}])  # d depends on itself: cut
    assert ts[1]["depends_on"] == ["T1"] and ts[3]["depends_on"] == []
    g = {"tasks": ts}
    assert gt.start_round(g)["id"] == "T3"  # b is blocked by a; c has the highest priority among ready ones
    ts[0]["status"] = "done"
    assert gt.start_round(g)["id"] == "T2"


def test_done_needs_evidence_and_verified_needs_check():
    g = {"tasks": gt.make_tasks([{"title": "train", "check": "C1"}], 1), "checks": [{"id": "C1", "status": "open"}]}
    log = gt.apply_updates(g, [{"id": "T1", "status": "done", "evidence": "I think it works"}], "accuracy 0.81 on dev")
    assert g["tasks"][0]["status"] != "done" and "without evidence" in log[0]
    gt.apply_updates(g, [{"id": "T1", "status": "done", "evidence": "accuracy 0.81 on dev"}], "... accuracy 0.81 on dev ...")
    assert g["tasks"][0]["status"] == "done" and not g["tasks"][0]["verified"]
    g["checks"][0]["status"] = "met"
    gt.mark_verified(g)
    assert g["tasks"][0]["verified"]
    assert gt.progress(g)["fraction"] == 1.0 and gt.progress(g)["basis"] == "checks"


def test_metric_only_from_outputs():
    g = {"template": gt.normalize({"metric": {"name": "acc", "direction": "max", "target": 0.9}}, "x")}
    assert not gt.record_metric(g, 0.95, "acc 0.95", "nothing like that here", 1)  # not in the outputs
    assert not gt.record_metric(g, 0.95, "acc 0.81", "acc 0.81", 1)  # quote does not contain the number
    assert gt.record_metric(g, 0.81, "acc 0.81", "final: acc 0.81", 1)
    assert gt.record_metric(g, 0.86, "acc 0.86", "final: acc 0.86", 2)
    s = gt.metric_summary(g)
    assert s["initial"] == 0.81 and s["best"] == 0.86 and abs(s["per_round_delta"][0] - 0.05) < 1e-9 and not s["reached"]


def test_goal_change_needs_approval():
    g = {"goal": "old", "template": gt.normalize({}, "old")}
    assert gt.propose_change(g, {"objective": "new", "why": ""}, 3) is None  # no reason, no proposal
    gt.propose_change(g, {"objective": "old, but on the public split only", "why": "private split unavailable (round 3 log)"}, 3)
    assert g["goal"] == "old" and g["pending_change"]
    rec = gt.decide_change(g, True)
    assert g["goal"].startswith("old, but") and rec["decision"] == "accepted" and "pending_change" not in g


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
