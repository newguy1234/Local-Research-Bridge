"""Same prompts as bench_speed.py, sent to a llama-server (OpenAI API) so the two backends compare like for like.
Usage: .venv\\Scripts\\python.exe bench_speed_llama.py [port]"""
import json
import sys
import urllib.request

PROMPTS = [  # same as bench_speed.py
    "Write a Python function that parses a BibTeX file into a list of dicts, with a docstring and two tests.",
    "Explain BM25 ranking step by step with the formula and a small worked example.",
    "Summarise the trade-offs between LoRA and full fine-tuning for a 30B model in a table.",
]

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8792
EDIT = ("Here is a file. Rewrite it in full with type hints added to every function, changing nothing else.\n\n"
        + open(__file__.replace("bench_speed_llama.py", "library_graph.py"), encoding="utf-8").read()[:5000])


def run(prompt, n=600):
    req = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
           "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(req).encode(),
                                                                 {"Content-Type": "application/json"}), timeout=1800).read())
    t = r.get("timings", {})
    return t.get("predicted_n", 0), t.get("predicted_ms", 1) / 1000, t.get("draft_n", 0), t.get("draft_n_accepted", 0)


run("hi", 8)
toks = secs = 0
for name, p in [("bibtex", PROMPTS[0]), ("bm25", PROMPTS[1]), ("lora", PROMPTS[2]), ("edit-file", EDIT)]:
    n, d, dn, da = run(p)
    if name != "edit-file":
        toks, secs = toks + n, secs + d
    print(f"llama-server {name:10s} {n:4d} tokens in {d:5.1f} s = {n / d:5.1f} tok/s; drafts accepted {da}/{dn}", flush=True)
print(f"llama-server MEAN (first 3, as bench_speed.py) {toks / secs:5.1f} tok/s over {toks} tokens", flush=True)
