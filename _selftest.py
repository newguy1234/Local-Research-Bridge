"""Verify outline finds markers in app.py; delete me afterwards."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
lines = (HERE / "app.py").read_text(encoding="utf-8", errors="replace").splitlines()
heads = [(i, l) for i, l in enumerate(lines, 1)
         if l.strip().startswith("#") or l.strip().startswith("//")
         or l.strip().startswith("*") or (i == 1 and l.strip().startswith('"""'))]
heads = heads[:200]
out = "\n".join(f"{i}: {l.rstrip()[:100]}" for i, l in heads) or "(none)"
print(f"app.py outline: {len(lines)} lines, {len(heads)} markers")
print(out[:1200])
