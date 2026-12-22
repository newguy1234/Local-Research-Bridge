# i029 regression tests: fit_history must guarantee fit; brief caps; wait extension logic presence
import ast, re, sys, types
# extract fit_history + deps from app.py without importing app (heavy deps)
src=open('app.py').read().replace('\r\n','\n')
tree=ast.parse(src)
want={'text_tokens','est_tokens','checkpoint_compact','fit_history','shrink_history'}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in want]
consts=[n for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in ('CHECKPOINT_MARK','CHECKPOINT_STUB','CJK_CHARS')]
mod=ast.Module(body=consts+nodes,type_ignores=[])
import pathlib as _pl; sys.path.insert(0,'.')
import integrity as _integrity  # checkpoint_compact now verifies via integrity
ns={'re':re,'json':__import__('json'),'os':__import__('os'),'integrity':_integrity}
exec(compile(mod,'app-extract','exec'),ns)
fit,est=ns['fit_history'],ns['est_tokens']
make_tools=lambda:[{"type":"function","function":{"name":f"t{i}","description":"x"*800,"parameters":{"type":"object","properties":{}}}} for i in range(30)]
tools=make_tools()
# 1: huge brief+system at recovery ctx 4096 and 16384 must fit budget
for ctx in (4096,16384,65536):
    tools=make_tools()
    msgs=[{"role":"system","content":"S"*20000},{"role":"user","content":"GOAL "+"B"*60000+" THIS ROUND do X"}]
    msgs+=[{"role":"tool","tool_name":"read","content":"T"*15000} for _ in range(6)]
    assert fit(msgs,ctx,tools) is True
    budget=int((ctx-min(2500,max(512,ctx//4)))*0.92)
    assert est(msgs,tools)<=budget,(ctx,est(msgs,tools),budget)
    assert any("THIS ROUND" in str(m.get("content")) for m in msgs) or ctx==4096
print("fit_history guarantee: 3/3 ctx sizes")
# 2: small history untouched
msgs=[{"role":"system","content":"hi"},{"role":"user","content":"q"}]
assert fit(msgs,32768,[]) is False and msgs[1]["content"]=="q"
print("no-op when fits: ok")
# 3: goals.py source invariants
g=open('goals.py').read()
for s in ["max(16384, int(65536 * recovery.ctx_scale(g)))","fit_prompt(prompt, int(opts[\"ctx\"] * 0.45)",
          "g['notes'][-6:]","g['objections'][:6]","ktree[:6000]","recovery.ctx_scale(g)))  # i029: critic",
          "auto-extended 30 min","last error lines"]:
    assert s in g,s
a=open('app.py').read()
assert "prompt is longer than the context" in a
print("goals/app invariants: 8/8")
