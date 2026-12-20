"""The 3-seat critic panel: integrity is never weakened by a vote, 'the check is wrong' needs 2 seats, agreed points
come first, progress is the median, seat 1 stays the base verdict."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goal_panel as gp


def seat(progress="some", integrity="ok", objections=(), unsupported=(), problems=(), reasons=(), **kw):
    return {"progress": progress, "integrity": integrity, "objections": list(objections), "unsupported": list(unsupported),
            "check_problems": list(problems), "integrity_reasons": list(reasons), **kw}


def test_one_seat_flagging_gaming_is_enough():
    m = gp.merge([("a", "critic", seat()), ("b", "methods", seat()),
                  ("c", "devil's advocate", seat(integrity="suspect", reasons=["print(0.91): hardcoded score"]))])
    assert m["integrity"] == "suspect"
    assert m["integrity_reasons"] == ["[devil's advocate] print(0.91): hardcoded score"]


def test_check_problem_needs_two_seats():
    one = gp.merge([("a", "critic", seat(problems=[{"id": "C2", "why": "expects a file it is not given"}])),
                    ("b", "methods", seat()), ("c", "devil's advocate", seat())])
    assert one["check_problems"] == []
    two = gp.merge([("a", "critic", seat(problems=[{"id": "C2", "why": "expects a file it is not given"}])),
                    ("b", "methods", seat(problems=[{"id": "C2", "why": "input missing"}])), ("c", "devil's advocate", seat())])
    assert [p["id"] for p in two["check_problems"]] == ["C2"] and two["check_problems"][0]["why"].startswith("[2/3 critics]")


def test_agreed_objections_first_and_labelled():
    m = gp.merge([
        ("a", "critic", seat(objections=["Add a learning-rate sweep", "The validation split leaks test speakers into training"])),
        ("b", "methods", seat(objections=["Validation split leaks speakers from the test set into training data"])),
        ("c", "devil's advocate", seat(objections=["The gain of 0.3 points is within seed noise"]))])
    assert m["objections"][0].startswith("[2/3 critics agree]") and "leaks" in m["objections"][0]
    assert "[critic] Add a learning-rate sweep" in m["objections"]
    assert "[devil's advocate] The gain of 0.3 points is within seed noise" in m["objections"]
    assert m["agreed"] == 1


def test_progress_median_and_base_from_seat_one():
    m = gp.merge([("a", "critic", seat(progress="good", next="run the ablation", summary="s1")),
                  ("b", "methods", seat(progress="none", next="other")), ("c", "devil's advocate", seat(progress="some"))])
    assert m["progress"] == "some"
    assert m["next"] == "run the ablation" and m["summary"] == "s1"
    assert [p["role"] for p in m["panel"]] == ["critic", "methods", "devil's advocate"]


def test_missing_seats_are_skipped():
    m = gp.merge([("a", "critic", {}), ("b", "methods", seat(progress="good", next="x")), ("c", "devil's advocate", {})])
    assert m["progress"] == "good" and m["next"] == "x" and len(m["panel"]) == 1
    assert gp.merge([("a", "critic", {})]) == {}


def test_seat_models_rotate():
    g = {"model": "worker:27b", "panel_models": ["hermes:36b", "gemma:31b"]}
    assert [s[0] for s in gp.seat_models(g, "critic:27b", 3)] == ["critic:27b", "worker:27b", "gemma:31b"]
    assert gp.seat_models(g, "critic:27b", 4)[2][0] == "hermes:36b"
    assert gp.seat_models({"model": "w"}, "c", 1)[2][0] == "c"  # no list, no stuck critic: the critic model
    assert gp.seat_models({"model": "w", "stuck_critic": "h"}, "c", 1)[2][0] == "h"


def test_grouper_merges_paraphrases_and_bad_answers_fall_back():
    seats = [("a", "critic", seat(objections=["Fit the scaler inside each fold", "Add a sweep"])),
             ("b", "methods", seat(objections=["StandardScaler sees the validation folds"])),
             ("c", "devil's advocate", seat(objections=["Mean and variance leak from validation data"]))]
    good = gp.merge(seats, grouper=lambda texts: [[0, 2, 3], [1]])  # points 0, 2 and 3 are the same leak
    assert good["objections"][0] == "[3/3 critics agree] Fit the scaler inside each fold" and good["agreed"] == 1
    assert "[critic] Add a sweep" in good["objections"]
    for bad in (lambda t: [[0, 1]], lambda t: [[0, 0, 1, 2, 3]], lambda t: "nonsense", lambda t: 1 / 0):
        m = gp.merge(seats, grouper=bad)  # incomplete, duplicated, malformed or failing answers: word overlap instead
        assert len(m["objections"]) == 4 and m["agreed"] == 0, m["objections"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
