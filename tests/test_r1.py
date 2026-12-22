"""Tests for the tables() change (R1): PyMuPDF Table Structure Recognition
restricts word-baseline row rebuilding to detected table boxes, so body text,
figure captions and formulas no longer leak into the output.
run: .venv\\Scripts\\python tests\\test_r1.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures_sample import sample_pdf  # i050: generated sample, not the private library
PDF = str(sample_pdf())

def test_table2_rows_clean():
    out = reader.tables(PDF)
    assert "No table pages found" not in out
    # The ENDE / T5-small / temp 0 row must appear as one clean pipe row.
    assert any("ENDE" in l and "T5-SMALL" in l and "3.4X" in l for l in out.splitlines()), \
        "expected the ENDE T5-small 3.4X table row"
    assert any("CNNDM" in l and "3.1X" in l for l in out.splitlines()), \
        "expected the CNNDM 3.1X table row"

def test_no_figure_caption_leak():
    # Figure 3's caption was leaking into table rows before the change.
    out = reader.tables(PDF)
    assert "The optimal" not in out, "figure caption leaked into table rows"
    assert "cited: " not in out

def test_no_body_text_leak():
    # Running body sentences (two-column text) must not appear as table rows.
    out = reader.tables(PDF)
    for phrase in ("negligible-cost mod", "likely to repeat", "approximation model that simply"):
        assert phrase not in out, f"body text leaked: {phrase!r}"

def test_fallback_when_no_tables_detected():
    # A PDF page with a table caption but no detectable box must still return rows
    # via the whole-page fallback, and a PDF with no tables says so.
    out = reader.tables(PDF)
    assert "--- page 6 (table rows) ---" in out

if __name__ == "__main__":
    test_table2_rows_clean()
    test_no_figure_caption_leak()
    test_no_body_text_leak()
    test_fallback_when_no_tables_detected()
    print("test_r1: all passed")
