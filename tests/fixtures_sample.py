"""Sample fixtures for tests that used to need the user's private paper
library (i050). Everything is generated in a temp folder: no private files,
no network, same result on CI and on the user's PC."""
import json
import tempfile
from pathlib import Path


def sample_pdf(path=None, pages=6):
    """A small paper-like PDF: Abstract p.1, a ruled table p.2, Experiments p.6,
    'speedup' throughout, and no 'learning rate' anywhere."""
    import fitz
    path = Path(path or Path(tempfile.mkdtemp()) / "sample_paper.pdf")
    doc = fitz.open()
    texts = [
        "Abstract\nFast inference with speculative decoding gives a speedup.",
        "Table 2: Results\nModel  Dataset  Speedup",
        "Method\nThe draft model proposes tokens; the target model verifies them. Speedup grows with acceptance.",
        "Analysis\nAcceptance rate and speedup are reported for every setting.",
        "Related work\nEarlier speedup methods are compared here.",
        "Experiments\nTable 3: More results\nENDE    T5-SMALL    3.4X\nCNNDM    T5-SMALL    3.1X\nWe measure speedup on every dataset.",
    ]
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), texts[i % len(texts)], fontsize=11)
        if i == 1:  # ruled table so find_tables() sees real table boxes
            rows = [["ENDE", "T5-SMALL", "3.4X"], ["CNNDM", "T5-SMALL", "3.1X"],
                    ["ENDE", "T5-BASE", "2.9X"]]
            x0, y0, cw, rh = 72, 120, 130, 24
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    rect = fitz.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
                    page.draw_rect(rect)
                    page.insert_text((rect.x0 + 6, rect.y0 + 16), cell, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def long_pdf(path=None, pages=65):
    """A >60-page PDF for the partly-indexed warning (i039)."""
    import fitz
    path = Path(path or Path(tempfile.mkdtemp()) / "long_paper.pdf")
    doc = fitz.open()
    for i in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i} about speculative decoding speedup token{i}.", fontsize=11)
    doc.save(path)
    doc.close()
    return path


def sample_library():
    """Temp paper library with one record + its sample PDF. Returns (dir, pdf)."""
    d = Path(tempfile.mkdtemp())
    (d / "pdfs").mkdir()
    pdf = sample_pdf(d / "pdfs" / "arxiv_2211.17192.pdf")
    rec = {"id": "arxiv:2211.17192",
           "title": "Fast Inference from Transformers via Speculative Decoding",
           "authors": ["Sample Author"], "year": "2022", "arxiv": "2211.17192",
           "summary": "Speculative decoding speedup for fast inference.",
           "findings": ["speedup up to 3.4X"], "notes": "", "tags": ["inference"],
           "library_pdf": str(pdf)}
    (d / "papers.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return d, pdf


def sample_improvements():
    """Small stand-in for data/improvements.json (i085).

    The real tracker is private (data/ is git-ignored), so a clean clone or
    CI checkout has no improvements.json and test_wave3/4/5 used to crash
    with FileNotFoundError. This sample carries the wave 3/4/5 items with
    the statuses those tests assert, so the same checks run everywhere.
    """
    done = [f"i{n:03d}" for n in
            (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 17,
             18, 19, 20, 21, 22)]
    items = [{"id": iid, "title": f"sample {iid}", "status": "done",
              "note": "sample fixture (i085): done in its wave"} for iid in done]
    # i008 support is done, activation (Ollama env + restart) still pending
    items.append({"id": "i008", "title": "sample i008", "status": "in progress",
                  "note": "sample fixture (i085): activation pending"})
    return items


def improvements_items(root):
    """{id: item} from the real tracker when present (the user's PC, where
    drift should fail the wave tests), else the i085 sample, said out loud
    so a clean-copy run is never a silent skip."""
    real = Path(root) / "data" / "improvements.json"
    if real.is_file():
        return {i["id"]: i for i in json.loads(real.read_text(encoding="utf-8"))}
    print("NOTE: data/improvements.json absent (clean copy/CI); "
          "using tests/fixtures_sample.sample_improvements() (i085)")
    return {i["id"]: i for i in sample_improvements()}
