"""Tests for the 2026-12-18 speed and input changes (fake Ollama, no GPU needed):
1. tool calls the model writes as text (Qwen3-Coder's XML form, JSON in <tool_call>) are run, values typed by the schema;
2. an instruction typed while the agent works is read at its next step, and also after an answer has started;
3. a turn's new messages no longer repeat the user's question;
4. a model that refuses 'think' is not sent it again;
5. the KV-cache estimate never rises above the old 0.12 MB per token;
6. the project's Markdown files are listed, environments and hidden folders skipped."""
import json
import sys
import tempfile
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.argv = ["app.py"]
import app  # noqa: E402

REAL_OPEN = app.ollama_open  # the tests below replace it with fakes


class Fake:
    def __init__(self, lines):
        self.lines = [json.dumps(x).encode() + b"\n" for x in lines]

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


def setup(fake_open):
    app.ollama_open = fake_open
    app.place_wait = lambda *a, **k: True
    app.max_fit_ctx = lambda m: 16384
    app.on_gpu = lambda m: True
    app.unload_all = lambda keep=None: None
    app.get = lambda p: {"models": [{"name": "qwen3-coder:30b"}]} if p == "/api/tags" else {"models": []}


def chat(cid="", content="test", preload=False):
    ev = []
    app.chat({"model": "qwen3-coder:30b", "chat_id": cid, "messages": [{"role": "user", "content": content}],
              "options": {"tools": True, "monitor": False, "preload": preload, "level": "standard", "think": False}}, ev.append)
    return ev


def test_text_tool_calls():
    names = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in app.BUILTIN + app.reader.TOOLS}
    c = app.text_tool_calls("Searching.\n<function=search_papers>\n<parameter=query>\n2211.17192\n</parameter>\n"
                            "<parameter=k>\n5\n</parameter>\n</function>\n</tool_call>", names)
    assert c == [{"function": {"name": "search_papers", "arguments": {"query": "2211.17192", "k": 5}}}], c
    c = app.text_tool_calls('<tool_call>{"name": "read_paper", "arguments": {"id": "arxiv:1"}}</tool_call>', names)
    assert c[0]["function"]["arguments"] == {"id": "arxiv:1"}
    assert app.text_tool_calls("<function=delete_everything><parameter=p>/</parameter></function>", names) == []


def test_text_tool_call_is_run():
    ran, n = [], {"v": 0}

    def fake(req, timeout=None):
        n["v"] += 1
        if n["v"] == 1:  # what qwen3-coder:30b wrote: no opening <tool_call>, so Ollama gave it back as text
            return Fake([{"message": {"content": "I'll search.\n<function=search_papers>\n<parameter=query>\nmedusa\n</parameter>\n</function>\n</tool_call>"}}, {"done": True}])
        return Fake([{"message": {"content": "Found it."}}, {"done": True}])
    setup(fake)
    real = app.run_tool
    app.run_tool = lambda name, a, o: ran.append((name, a)) or "result"
    try:
        ev = chat()
    finally:
        app.run_tool = real
    assert ran == [("search_papers", {"query": "medusa"})], ran
    assert "Found it." in "".join(e["text"] for e in ev if e["type"] == "token")


def test_instruction_read_at_next_step_and_no_repeated_question():
    seen, n = [], {"v": 0}

    def fake(req, timeout=None):
        n["v"] += 1
        seen.append([m["content"] for m in req["messages"] if m["role"] == "user"])
        if n["v"] == 1:
            with app.INBOX_LOCK:  # the user types while the first step runs
                app.INBOX["c1"].append({"id": "q1", "text": "Also give the year."})
            return Fake([{"message": {"content": "", "tool_calls": [{"function": {"name": "search_papers", "arguments": {"query": "x"}}}]}}, {"done": True}])
        return Fake([{"message": {"content": "Answer with the year."}}, {"done": True}])
    setup(fake)
    real = app.run_tool
    app.run_tool = lambda name, a, o: "result"
    try:
        ev = chat("c1", preload=True)
    finally:
        app.run_tool = real
    assert any(e["type"] == "inject" and e["id"] == "q1" for e in ev)
    assert any("Also give the year." in u for u in seen[1]), "the second step must see the new instruction"
    done = next(e for e in ev if e["type"] == "done")["messages"]
    assert done[0]["role"] == "assistant", "the turn's messages must not start with the question again"
    assert any("Also give the year." in (m.get("content") or "") for m in done)


def test_instruction_after_answer_started():
    n = {"v": 0}

    def fake(req, timeout=None):
        n["v"] += 1
        if n["v"] == 1:
            with app.INBOX_LOCK:  # typed while the final answer was being written
                app.INBOX["c2"].append({"id": "q2", "text": "Make it shorter."})
            return Fake([{"message": {"content": "A long answer."}}, {"done": True}])
        return Fake([{"message": {"content": "Short."}}, {"done": True}])
    setup(fake)
    ev = chat("c2")
    assert n["v"] == 2 and any(e["type"] == "inject" for e in ev)


def test_no_think_remembered():
    calls = []

    class Resp:
        pass

    def fake_urlopen(r, timeout=None):
        body = json.loads(r.data)
        calls.append("think" in body)
        if "think" in body:
            raise urllib.error.HTTPError(r.full_url, 400, "bad", {}, __import__("io").BytesIO(b'{"error":"model does not support thinking"}'))
        return Resp()
    real = app.urllib.request.urlopen
    app.urllib.request.urlopen = fake_urlopen
    try:
        app.NO_THINK.discard("m")
        REAL_OPEN({"model": "m", "think": False, "messages": []})
        REAL_OPEN({"model": "m", "think": False, "messages": []})
    finally:
        app.urllib.request.urlopen = real
    assert calls == [True, False, False], calls  # refused once, then never sent again


def test_kv_estimate_never_higher():
    real = app.urllib.request.urlopen

    class R:
        def __init__(self, d):
            self.d = d

        def read(self):
            return json.dumps(self.d).encode()
    shapes = {"small": {"general.architecture": "x", "x.block_count": 48, "x.attention.head_count_kv": 4, "x.attention.key_length": 128},
              "big": {"general.architecture": "x", "x.block_count": 64, "x.attention.head_count_kv": 40, "x.attention.key_length": 128}}
    app.urllib.request.urlopen = lambda r, timeout=None: R({"model_info": shapes[json.loads(r.data)["model"]]})
    try:
        app._KV.clear()
        assert abs(app.kv_mb_per_token("small") - 0.09375) < 1e-9  # qwen3-coder:30b's shape: 1536 MiB at 16k, as Ollama logs
        assert app.kv_mb_per_token("big") == 0.12
    finally:
        app.urllib.request.urlopen = real
        app._KV.clear()


def test_md_files():
    d = Path(tempfile.mkdtemp())
    (d / "README.md").write_text("# hi", encoding="utf-8")
    (d / "docs").mkdir()
    (d / "docs" / "plan.md").write_text("x", encoding="utf-8")
    for skip in (".venv", "node_modules", ".git"):
        (d / skip).mkdir()
        (d / skip / "skip.md").write_text("x", encoding="utf-8")
    (d / "notes.txt").write_text("x", encoding="utf-8")
    assert [f["rel"] for f in app.md_files(str(d))] == ["README.md", "docs/plan.md"]


if __name__ == "__main__":
    for f in (test_text_tool_calls, test_text_tool_call_is_run, test_instruction_read_at_next_step_and_no_repeated_question,
              test_instruction_after_answer_started, test_no_think_remembered, test_kv_estimate_never_higher, test_md_files):
        f()
        print("ok", f.__name__)
