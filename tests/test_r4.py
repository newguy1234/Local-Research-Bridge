"""Tests for the R4 change (MiniCheck-style grounding, arXiv 2404.10774):
a claim that cannot be grounded in the source should be *detected as absent* in
one pass, not re-hunted. Concretely: reader.find now returns a DEFINITIVE
"NOT FOUND" verdict (all N pages searched, treat as absent, don't guess, don't
re-search) instead of the old ambiguous "may be in a raster figure" line that
sent the agent off to re-read pages/figures for 11+ calls on the negative task.

   * find(present)   -> still lists real hits with their pages
   * find(absent)    -> starts with "NOT FOUND", names the page count, says
                        "does not appear in the extracted text", tells the model
                        to answer that the value is not given, to not guess, and
                        to not re-search
   * read(..., mode="find") -> passes the same verdict through to the tool

run: .venv\\Scripts\\python tests\\test_r4.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import reader
from pathlib import Path

PDF = Path(os.path.expanduser("~/OneDrive/ClaudePaperLibrary/pdfs/arxiv_2211.17192.pdf"))
assert PDF.exists(), "expected the speculative decoding PDF in the shared library"

# A term that definitely occurs (the paper reports "speedup" many times) and one
# that does not (it never reports a training learning rate for T5-small).
PRESENT = "speedup"
ABSENT = "learning rate"


def test_find_present_still_lists_hits():
    out = reader.find(PDF, PRESENT)
    assert out.strip(), "expected hits for a present term"
    assert "page" in out, "hits should be tagged with a page number"
    assert not out.startswith("NOT FOUND"), "a present term must not read as absent"


def test_find_absent_is_definitive():
    out = reader.find(PDF, ABSENT)
    assert out.startswith("NOT FOUND"), "absent term should open with a definitive verdict"
    assert "does not appear in the extracted text" in out
    assert "not stated" in out or "not given" in out.lower() or "does NOT state" in out
    assert "Do not guess" in out, "should tell the model not to invent a value"
    assert "Do not keep re-searching" in out, "should stop the re-hunt loop"


def test_find_absent_names_page_count():
    out = reader.find(PDF, ABSENT)
    n_pages = len(reader._doc(PDF))
    assert f"the {n_pages} pages" in out, "verdict should state how many pages were searched"


def test_read_find_mode_passes_verdict():
    out = reader.read(str(PDF), mode="find", term=ABSENT)
    assert out.startswith("NOT FOUND"), "read(mode=find) should carry the definitive verdict"
    out2 = reader.read(str(PDF), mode="find", term=PRESENT)
    assert "page" in out2 and not out2.startswith("NOT FOUND")


def test_find_absent_does_not_claim_raster_maybe():
    # The old message implied the value *might* be in a raster figure and kept the
    # model searching. The new one may mention a raster blind spot but must frame
    # it as the *only* blind spot, not as the likely explanation.
    out = reader.find(PDF, ABSENT)
    assert "it may be in a raster figure" not in out, "old ambiguous message must be gone"


print("OK: reader.find now returns a definitive NOT FOUND verdict (R4, MiniCheck grounding)")
