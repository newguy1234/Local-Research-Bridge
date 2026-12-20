"""Lessons are retrieved by relevance and marked verified/hypothesis; a finished goal leaves a summary for planning."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goals
import goal_template as gt

tmp = Path(tempfile.mkdtemp())
goals.LESSONS, goals.SUMMARIES = tmp / "lessons.jsonl", tmp / "summaries.jsonl"


def test_retrieval_without_kinds():
    goals.LESSONS.write_text(
        '{"t":"1","kinds":[],"lesson":"Class weights fixed minority-class recall on imbalanced text classification","evidence":"F1 0.61 to 0.66","verdict":"worked","seen":2}\n'
        '{"t":"2","kinds":[],"lesson":"Caching HTTP responses cut scraper runtime","evidence":"40 min to 6 min","verdict":"worked","seen":1}\n', encoding="utf-8")
    out = goals.lessons_block([], 5, "improve macro F1 on an imbalanced text classification dataset")
    assert "Class weights" in out and "scraper" not in out and "[verified" in out


def test_goal_summary_and_similar():
    g = {"id": "g1", "goal": "improve macro F1 on imbalanced text classification", "status": "won", "round": 3,
         "checks": [{"id": "C1", "status": "met"}], "tasks": gt.make_tasks(["baseline", "class weights"]),
         "iterations": [{"round": 2, "attempt": "class weights 1:3", "outcome": "F1 0.70", "passed": ["C1"], "progress": "good"}],
         "recovery": {"history": [{"class": "timeout"}]}}
    g["tasks"][0]["status"] = "done"
    s = goals.store_goal_summary(g)
    assert s["worked"] and s["error_patterns"] == {"timeout": 1} and s["procedure"] == ["baseline"]
    assert "class weights 1:3" in goals.similar_goals("raise F1 for an imbalanced text classification task")
    assert any(l.get("source") == "goal-end-verified" for l in goals.load_lessons())


if __name__ == "__main__":
    test_retrieval_without_kinds(); test_goal_summary_and_similar(); print("all passed")
