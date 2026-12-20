"""The Knowledge tab's outline: nested field > subfield > method > result, with search keeping matching branches."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kg

kg.DB = Path(tempfile.mkdtemp()) / "kg.sqlite3"


def test_outline():
    f = kg.add_node("NLP", "field")
    s = kg.add_node("Retrieval-augmented generation", "subfield")
    m = kg.add_node("Reranking", "method", "cross-encoder rerank of top-50")
    r = kg.add_node("macro-F1 0.71", "result")
    other = kg.add_node("Vision", "field")
    for a, b, rel in ((s, f, "subfield_of"), (m, s, "belongs_to")):
        kg.add_edge(a, b, rel)
    kg.add_edge(m, r, "tested_in_project", "run 3")
    ids = lambda n: n["id"] if isinstance(n, dict) else n
    o = kg.outline()
    nlp = next(x for x in o["roots"] if x["label"] == "NLP")
    assert nlp["children"][0]["children"][0]["label"] == "Reranking"
    assert nlp["children"][0]["children"][0]["children"][0]["label"] == "macro-F1 0.71" and nlp["size"] == 4
    found = kg.outline("rerank")
    assert [x["label"] for x in found["roots"]] == ["NLP"]  # Vision has no match and is dropped


if __name__ == "__main__":
    test_outline(); print("all passed")
