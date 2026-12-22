import os, sys, tempfile, json
os.environ["BRIDGE_NO_WAKE"] = "1"  # i049
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guard, tasks, integrity
# i047
for ok in ["python train.py --model model.pt", "print('information')", "nvidia-smi --format=csv", "echo confirm results"]:
    assert not guard.risky_command(ok), ok
for bad in ["del x", "del\tx", "format D:", "curl.exe http://x", "pip install x", "git push"]:
    assert guard.risky_command(bad), bad
# i048 legacy timer
with tempfile.TemporaryDirectory() as td:
    tasks.FILE = Path(td)/"tasks.json"; tasks.RESULTS = Path(td)
    tasks.FILE.write_text(json.dumps([{"id":"k","when":"2026-12-22T04:30:00","repeat_minutes":1440,"status":"waiting"}]))
    ts = tasks.listing(); assert ts[0]["due"].endswith("04:30:00") and ts[0]["runs"] == []
    assert tasks.run_tool("list_timers", {})
# i060/i061/i065/i062
assert "LOCKED RULES" in integrity.compact_preserving_pinned("x"*9000, 500)
assert integrity.evidence_ok("done", "PASS 0.6130") and not integrity.evidence_ok("done", "trust me")
assert integrity.check_links("no links") == []
assert integrity.openalex_retracted("") is None
print("i047/i048/i060/i061/i065 PASS")
