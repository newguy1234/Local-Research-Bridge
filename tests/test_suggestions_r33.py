import ast, pathlib
base = pathlib.Path(__file__).resolve().parent.parent
def load(file, names):
    tree = ast.parse((base/file).read_text(encoding="utf-8"))
    ns = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            exec(compile(ast.Module([n], []), file, "exec"), ns)
    return ns
app = load("app.py", {"truncation_hint", "truncate_tool_result"})
goals = load("goals.py", {"finished_job_tails"})
log = "\n".join(f"line {i} " + "x"*40 for i in range(500)) + "\nSMOKE PASS\nDONE"
out = app["truncate_tool_result"]("run_command", {}, log, 2000)
assert "SMOKE PASS" in out and out.rstrip().endswith("identical call.]") or "DONE" in out, out[-300:]
assert "DONE" in out
assert "line 0 " not in out
# no mid-line cut: every kept log line is whole
for line in out.splitlines():
    if line.startswith("line "):
        assert line.endswith("x"*40), line
read = app["truncate_tool_result"]("read_file", {"start":1,"lines":200}, log, 2000)
assert "line 0 " in read  # reads keep head + paging hint
short = app["truncate_tool_result"]("run_command", {}, "ok", 2000)
assert short == "ok"
ev = [{"type":"tool_result","name":"job log","text":log}]
tails = goals["finished_job_tails"](ev)
assert "SMOKE PASS" in tails and "DONE" in tails
assert tails.count("\n") <= 52
html = (base/"index.html").read_text(encoding="utf-8")
assert "e.events == null" in html and "p.steps ?? 0" in html and "e.step_downs ?? 0" in html
print("6/6 passed")
