"""i025/i026/i028 measurement+logging tests. Extracts app.py functions by AST
(app.py imports PC-only modules), imports bench_agent/git_publish directly."""
import ast, json, os, re, sys, tempfile
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_agent, git_publish

src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
tree = ast.parse(src)
want = {"dflash_counters", "prefix_reuse_summary", "question_last_ok",
        "_effort_log_path", "record_effort", "effort_stats"}
ns = {"re": re, "os": os, "json": json, "datetime": datetime, "Path": Path,
      "HERE": Path(tempfile.mkdtemp())}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), "app.py", "exec"), ns)
assert want <= set(ns), want - set(ns)

n = 0
def check(cond, msg):
    global n; n += 1; assert cond, msg

# i025 log counters
log = "spec common_specu: statistics draft-dflash2: #calls = 10, #gen drafts = 100, #acc drafts = 73"
c = ns["dflash_counters"](log_text=log)
check(c["calls"] == 10 and c["drafts_generated"] == 100 and c["drafts_accepted"] == 73, c)
check(c["acceptance_rate"] == 0.73 and c["accepted_per_step"] == 7.3, c)
# i025 api counters, no counters -> {}
c2 = ns["dflash_counters"]({"speculative": {"draft_tokens": 50, "accepted_tokens": 31}, "eval_count": 9})
check(c2.get("speculative.draft_tokens") == 50, c2)
check(ns["dflash_counters"]({"eval_count": 100, "eval_duration": 5}) == {}, "tok/s is not a counter")
check(ns["dflash_counters"](log_text="nothing here") == {}, "no log evidence")

# i028 prefix reuse
steps = [{"prefix_hash": "a", "prefix_changed": False, "cache_proxy": 0.9, "ttft_s": 2.0},
         {"prefix_hash": "a", "prefix_changed": False, "cache_proxy": 0.8, "ttft_s": 0.5},
         {"prefix_hash": "b", "prefix_changed": True, "cache_proxy": 0.1, "ttft_s": 3.0},
         {"prefix_hash": "b", "prefix_changed": False, "cache_proxy": 0.7, "ttft_s": 0.7}]
s = ns["prefix_reuse_summary"](steps)
check(s["steps"] == 4 and s["distinct_prefixes"] == 2 and s["prefix_changes"] == 1, s)
check(s["reuse_steps"] == 2 and s["reuse_rate"] == round(2/3, 4), s)
check(s["ttft_reused_mean_s"] == 0.6 and s["ttft_changed_mean_s"] == 3.0, s)
check(ns["prefix_reuse_summary"]([])["reuse_rate"] is None, "empty")
check(ns["question_last_ok"]([{"role": "system"}, {"role": "user"}]), "q last")
check(not ns["question_last_ok"]([{"role": "system"}, {"role": "user"}, {"role": "system"}]), "sys mid")
check(not ns["question_last_ok"]([{"role": "user"}]), "no system")

# i026 logging + aggregate (counts only, prompt text dropped)
with tempfile.TemporaryDirectory() as td:
    opts = {"effort_log": str(Path(td) / "effort.jsonl")}
    check(ns["record_effort"]({"event": "step", "model": "m", "level": "standard",
          "effort": "medium", "step": 0, "failures": 0, "prefix_hash": "a",
          "prefix_changed": False, "cache_proxy": 0.9, "ttft_s": 1.0,
          "question_last": True, "prompt": "SECRET TEXT"}, opts), "record")
    ns["record_effort"]({"event": "step", "model": "m", "level": "standard",
          "effort": "low", "step": 1, "failures": 2, "prefix_hash": "a",
          "prefix_changed": False, "cache_proxy": 0.8, "ttft_s": 0.5,
          "question_last": True}, opts)
    ns["record_effort"]({"event": "step_down", "effort": "low", "why": "failing tool calls",
                         "failures": 2}, opts)
    ns["record_effort"]({"event": "answer_check", "answer_checked": 5,
                         "answer_flagged": 1}, opts)
    raw = Path(opts["effort_log"]).read_text()
    check("SECRET" not in raw, "no prompt text in log")
    st = ns["effort_stats"](opts)
    check(st["events"] == 4 and st["step_downs"] == 1, st)
    check(st["by_effort"] == {"medium": 1, "low": 2}, st)
    check(st["prefix_reuse"]["reuse_rate"] == 1.0, st)
    check(st["question_last_rate"] == 1.0 and st["answer_flagged_total"] == 1, st)
    check(ns["record_effort"]({"event": "step"}, {"effort_log": "off"}) is False, "opt out")

# bench row prefix reuse via ask() stats shape: reuse calc fields exist in source
bsrc = (Path(__file__).resolve().parent.parent / "bench_agent.py").read_text(encoding="utf-8")
check("prefix_reuse" in bsrc and "dflash_counters" in bsrc, "bench fields")

# git behind block (audit fix): publish refuses before staging when behind
class R:  # fake runner
    def __init__(self, outs): self.outs = outs; self.calls = []
    def __call__(self, args, **kw):
        self.calls.append(args)
        joined = " ".join(args)
        for key, val in self.outs.items():
            if key in joined:
                class X: pass
                x = X(); x.returncode, x.stdout, x.stderr = val; return x
        class X: pass
        x = X(); x.returncode, x.stdout, x.stderr = 0, "", ""; return x

fake = R({"rev-parse --is-inside-work-tree": (0, "true", ""),
          "symbolic-ref": (0, "main", ""),
          "rev-parse --abbrev-ref": (0, "origin/main", ""),
          "rev-list": (0, "0\t2", ""),
          "status": (0, " M app.py\0", ""),
          "ls-files": (0, "app.py\nmcp_servers.json", "")})
pv = git_publish.preview(runner=fake)
check(pv["behind"] == 2 and pv["ahead"] == 0, pv)
check(pv["tracked_private"] and pv["tracked_private"][0]["path"] == "mcp_servers.json", pv)
res = git_publish.publish("x", runner=fake)
check(not res["ok"] and "behind" in res["error"] and "non-fast-forward" in res["error"], res)
check(not any("add" in " ".join(c) for c in fake.calls), "nothing staged when behind")

print(f"{n}/{n} passed")
