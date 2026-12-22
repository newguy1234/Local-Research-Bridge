"""Tests for the R3 change (CARE-PO, arXiv 2611.12125): hand the agent the PDF path
up front so the follow-up paper_reader call needs no extra library/file lookup.
  * read_paper  -> includes "pdf": <path> in the JSON metadata when the PDF exists
  * search_papers -> each hit is annotated with its PDF path (rendered as a "pdf:" line)
  * fmt_hits    -> still omits the pdf line when a hit has none (backward-compat for search_files)
run: .venv\\Scripts\\python tests\\test_r3.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rag
import app
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures_sample import sample_library  # i050: generated sample library
import tempfile as _tf
_LIB, PDF = sample_library()
rag.LIBRARY = _LIB
rag.INDEX_DIR = Path(_tf.mkdtemp())  # i049: never the real index/
# The tool output normalises paths to POSIX form; accept either separator.
PDF_STR = PDF.as_posix()
PDF_ALT = str(PDF)


def _loaded_store():
    """A store with records + paper index loaded (no PDF text extraction needed)."""
    s = rag.Store()
    s.load_library(with_pdfs=False)
    assert "arxiv:2211.17192" in s.records, "record arxiv:2211.17192 should be in the library"
    return s


def _path_in(out):
    return PDF_STR in out or PDF_ALT in out


def test_fmt_hits_renders_pdf_line():
    hit = {"id": "arxiv:2211.17192", "title": "Speculative Decoding", "source": "record",
           "score": 1.0, "text": "fast inference", "pdf": "C:/x/arxiv_2211.17192.pdf"}
    out = rag.fmt_hits([hit])
    assert "pdf: C:/x/arxiv_2211.17192.pdf" in out, "fmt_hits must render the pdf path when present"


def test_fmt_hits_omits_pdf_when_absent():
    hit = {"id": "arxiv:2211.17192", "title": "Speculative Decoding", "source": "record",
           "score": 1.0, "text": "fast inference"}
    out = rag.fmt_hits([hit])
    assert "pdf:" not in out, "fmt_hits must not add a pdf line when a hit has none"
    assert "Speculative Decoding" in out


def test_read_paper_includes_pdf_path():
    app.store = _loaded_store()
    out = app.run_tool("read_paper", {"id": "arxiv:2211.17192"}, {"tool_chars": 20000})
    assert '"pdf"' in out, "read_paper JSON metadata must include the pdf field"
    assert _path_in(out), "read_paper must expose the real PDF path so paper_reader can use it"


def test_search_papers_hit_carries_pdf_path():
    app.store = _loaded_store()
    out = app.run_tool("search_papers", {"query": "Fast Inference from Transformers via Speculative Decoding"},
                       {})
    assert "arxiv:2211.17192" in out, "the target paper must rank in search_papers results"
    assert "pdf: " in out, "search_papers hits must be annotated with a pdf: line"
    assert _path_in(out), "the annotated pdf path must be the real library path"


if __name__ == "__main__":
    test_fmt_hits_renders_pdf_line()
    test_fmt_hits_omits_pdf_when_absent()
    test_read_paper_includes_pdf_path()
    test_search_papers_hit_carries_pdf_path()
    print("OK: all R3 tests passed")
