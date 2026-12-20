"""Whole-source reading: every page is chunked and read, fake quotes are dropped, the digest reports coverage."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import study

tmp = Path(tempfile.mkdtemp())
study.CACHE = tmp / "digests"


def make_pdf(n=7):
    import fitz
    doc = fitz.open()
    for i in range(1, n + 1):
        page = doc.new_page()
        page.insert_text((72, 72), f"Section {i}. Our method reaches accuracy 0.{80 + i} on benchmark B{i}. " + "filler words " * 60)
    p = tmp / "paper.pdf"
    doc.save(str(p))
    return p


class FakeApp:
    OLLAMA = "http://unused"
    calls = 0

    @staticmethod
    def text_tokens(s):
        return len(s) / 3.2


def test_digest_reads_every_page():
    pdf = make_pdf(7)
    seen_pages = []

    def fake_ask(app, model, prompt, ctx=8192, max_tokens=1400):
        FakeApp.calls += 1
        if "Merge these reading notes" in prompt:
            return {"tldr": "A method.", "bullets": [{"text": "It works", "page": 1}]}
        pages = [int(x) for x in __import__("re").findall(r"--- page (\d+) ---", prompt)]
        seen_pages.extend(pages)
        p = pages[0]
        return {"points": [{"text": f"point p{p}", "page": p}],
                "claims": [{"claim": "real", "quote": f"Our method reaches accuracy 0.{80 + p} on benchmark B{p}", "page": p},
                           {"claim": "invented", "quote": "We beat every baseline by 40 points", "page": p}]}
    study._ask = fake_ask
    study.CHUNK_TOKENS = 60  # force several parts
    d = study.digest(FakeApp, str(pdf), "m")
    assert sorted(set(seen_pages)) == list(range(1, 8)), seen_pages
    assert d["coverage"] == {"pages_read": 7, "pages_total": 7, "parts": d["coverage"]["parts"]} and d["coverage"]["parts"] > 1
    assert all("40 points" not in c["quote"] for c in d["results"]) and d["results"]
    md = study.bullets_md(d)
    assert "read 7 of 7 pages" in md and "Results, quoted" in md
    n = FakeApp.calls
    study.digest(FakeApp, str(pdf), "m")  # cached: no new model calls
    assert FakeApp.calls == n


def test_web_page_text():
    html = "<html><head><title>T</title><style>x{}</style></head><body><nav>menu</nav><h1>Hello</h1><p>Para one.</p><script>bad()</script></body></html>"
    import http.server, threading
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(html.encode())
        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    title, pages = study.web_pages(f"http://127.0.0.1:{srv.server_port}/")
    srv.shutdown()
    assert title == "T" and "Para one." in pages[0] and "bad()" not in pages[0] and "menu" not in pages[0]


if __name__ == "__main__":
    test_digest_reads_every_page(); test_web_page_text(); print("all passed")
