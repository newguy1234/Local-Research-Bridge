"""Writing-speed benchmark for local models: same prompts, thinking off, GPU, fixed context; reports tokens/s.
Usage: .venv\\Scripts\\python.exe bench_speed.py MODEL [MODEL ...]"""
import json
import sys
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
PROMPTS = [
    "Write a Python function that parses a BibTeX file into a list of dicts, with a docstring and two tests.",
    "Explain BM25 ranking step by step with the formula and a small worked example.",
    "Summarise the trade-offs between LoRA and full fine-tuning for a 30B model in a table.",
]


def run(model, prompt):
    req = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
           "keep_alive": "10m", "options": {"num_ctx": 16384, "num_predict": 600, "temperature": 0}}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/chat", json.dumps(req).encode(),
                                                                 {"Content-Type": "application/json"}), timeout=1800).read())
    return r["eval_count"], r["eval_duration"] / 1e9, r.get("load_duration", 0) / 1e9


for model in sys.argv[1:]:
    run(model, "hi")  # load first
    toks = secs = 0
    for p in PROMPTS:
        n, d, _ = run(model, p)
        toks, secs = toks + n, secs + d
        print(f"{model:32s} {n:4d} tokens in {d:5.1f} s = {n / d:5.1f} tok/s", flush=True)
    print(f"{model:32s} MEAN {toks / secs:5.1f} tok/s over {toks} tokens\n", flush=True)
    urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", json.dumps({"model": model, "keep_alive": 0}).encode(),
                                                  {"Content-Type": "application/json"}), timeout=60).read()
