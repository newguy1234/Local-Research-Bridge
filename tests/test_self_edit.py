"""Tests for Qwen's own changes: read_paper page ranges and edit_file line anchors (run: .venv\\Scripts\\python tests\\test_self_edit.py)."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag
import app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures_sample import sample_pdf  # i050: generated sample
PDF = str(sample_pdf())

def test_pdf_pages():
    p1, p6 = rag.pdf_text(PDF, max_pages=1, page_start=1), rag.pdf_text(PDF, max_pages=1, page_start=6)
    assert p1 and p6 and p1 != p6
    assert "Experiments" in p6 and "Abstract" in p1

def test_edit_ambiguous_and_line():
    d = tempfile.mkdtemp()  # i049/i050: temp isolation, never the real data/ folder
    f = os.path.join(d, "t.py"); open(f, "w").write("x = 1\ny = 2\nx = 1\n")
    # register the temp folder as a project in a temp projects file (i049 isolation)
    proj = Path(d) / "projects.json"
    proj.write_text(json.dumps({"tmpproj": {"folder": d}}))
    app.guard.PROJECTS = proj
    opts = {"code": True, "approval": "auto", "project": "tmpproj"}
    r = app.run_tool("edit_file", {"path": f, "old": "x = 1", "new": "x = 9"}, opts)
    assert "[1, 3]" in r, r
    r = app.run_tool("edit_file", {"path": f, "old": "x = 1", "new": "x = 9", "line": 3}, opts)
    assert open(f).read() == "x = 1\ny = 2\nx = 9\n", (r, open(f).read())
    r = app.run_tool("edit_file", {"path": f, "old": "x = 1", "new": "x = 9", "line": 2}, opts)
    assert open(f).read() == "x = 1\ny = 2\nx = 9\n"

if __name__ == "__main__":
    test_pdf_pages(); test_edit_ambiguous_and_line(); print("all passed")
