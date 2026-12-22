"""Offline tests for saving papers from the browser (websave.py) into a throwaway library."""
import base64
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import websave  # noqa: E402

PDF = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


def lib():
    d = Path(tempfile.mkdtemp())
    (d / "papers.jsonl").write_text(json.dumps({"id": "arxiv:2211.17192", "title": "Fast Inference from Transformers via Speculative Decoding",
                                                "arxiv": "2211.17192", "tags": []}) + "\n", encoding="utf-8")
    return d


def test_ids_from_urls():
    assert websave.ids_from("https://arxiv.org/pdf/2401.10774v2")[0] == "2401.10774"
    assert websave.ids_from("https://dl.acm.org/doi/pdf/10.1145/3600006.3613165")[1] == "10.1145/3600006.3613165"
    assert websave.ids_from("https://doi.org/10.1162/tacl_a_00638")[1] == "10.1162/tacl_a_00638"


def test_save_browser_pdf_and_dedupe():
    d = lib()
    r = websave.save({"title": "A Paper Saved From The Browser", "url": "https://example.org/p", "pdf_b64": base64.b64encode(PDF).decode()}, d)
    assert r["ok"] and r["status"] == "added" and r["pdf"] and Path(r["pdf"]).read_bytes() == PDF, r
    rec = [json.loads(x) for x in (d / "papers.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    assert "saved-from-edge" in rec["tags"] and rec["library_pdf"] == r["pdf"] and rec["pdf_sha256"]
    r2 = websave.save({"title": "A Paper Saved From The Browser", "url": "https://example.org/p", "pdf_b64": base64.b64encode(PDF).decode()}, d)
    assert r2["status"] in ("merged", "updated"), r2  # built-in paperlib wording
    assert "already" in r2["message"].lower(), r2  # i084: restored (was commented out mid-line)
    assert len(list((d / "pdfs").glob("*.pdf"))) == 1  # never a second copy


def test_existing_paper_found():
    d = lib()
    c = websave.check({"url": "https://arxiv.org/abs/2211.17192v2"}, d)
    assert c["in_library"] and c["id"] == "arxiv:2211.17192"


def test_refusals():
    d = lib()
    assert websave.save({"title": "x", "url": "https://sci-hub.se/10.1/x"}, d)["ok"] is False
    assert websave.save({"title": "x", "pdf_url": "https://libgen.rs/book.pdf"}, d)["ok"] is False
    r = websave.save({"title": "Not A Pdf", "pdf_b64": base64.b64encode(b"<html>login</html>").decode(), "want_pdf": True}, d)
    assert r["ok"] and not r["pdf"], r  # record saved, the fake 'PDF' is not
    assert websave.save({"url": "https://example.org/no-ids"}, d)["ok"] is False  # nothing identifiable


if __name__ == "__main__":
    for f in (test_ids_from_urls, test_save_browser_pdf_and_dedupe, test_existing_paper_found, test_refusals):
        f()
        print("ok", f.__name__)
