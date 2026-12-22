"""i031 one-click setup: shortcut module + setup/launcher files + git allowlist."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import desktop_shortcut as ds
import git_publish as gp

HERE = Path(__file__).resolve().parent.parent
passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print("ok  ", name)
    else:
        failed += 1
        print("FAIL", name)


# status: path shape, supported flag, exists is a bool
st = ds.status(env={"USERPROFILE": r"C:\Users\test"}, platform="win32")
check("status path", st["path"].replace("\\", "/").endswith("Desktop/Foliowick.lnk"))
check("status supported on win", st["supported"] is True)
check("status unsupported elsewhere", ds.status(platform="darwin")["supported"] is False)

# create: refuses off Windows without running anything
def boom(*a, **k):
    raise AssertionError("runner must not be called")

r = ds.create(runner=boom, platform="linux")
check("create refuses non-windows", r["ok"] is False and "Windows-only" in r["error"])

# create: happy path parses the PowerShell JSON and passes AppDir through
seen = {}
def fake_ok(cmd, **kw):
    seen["cmd"] = cmd
    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(
        {"ok": True, "path": r"C:\Users\test\Desktop\Foliowick.lnk",
         "shortcuts": [r"C:\Users\test\Desktop\Foliowick.lnk"]}), stderr="")

r = ds.create(runner=fake_ok, platform="win32", here=HERE, env={"USERPROFILE": r"C:\Users\test"})
check("create ok", r["ok"] is True and r["path"].endswith(".lnk"))
check("create calls powershell bypass+embedded script", "Bypass" in seen["cmd"]
      and any("WScript.Shell" in c for c in seen["cmd"]))

# create: PowerShell failure is reported, never faked
def fake_bad(cmd, **kw):
    return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps(
        {"ok": False, "error": "launcher not found"}), stderr="")

r = ds.create(runner=fake_bad, platform="win32", here=HERE)
check("create surfaces ps error", r["ok"] is False and "launcher not found" in r["error"])

def fake_raise(cmd, **kw):
    raise FileNotFoundError("powershell.exe")

r = ds.create(runner=fake_raise, platform="win32", here=HERE)
check("create surfaces missing powershell", r["ok"] is False and "PowerShell" in r["error"])

# setup / launcher files exist and contain the promised steps
setup = (HERE / "Setup Local Research Bridge.bat").read_text(errors="replace")
check("setup checks python", "where uv" in setup and "py -3.11" in setup and "python.org" in setup)
check("setup makes venv+installs", "uv venv .venv" in setup and "requirements.txt" in setup)
check("setup creates shortcut", "make-desktop-shortcut.ps1" in setup)
check("setup names Foliowick button", 'look for "Foliowick"' in setup)
check("setup launches app", "Local Research Bridge.vbs" in setup)
check("setup no admin", "runas" not in setup.lower())

launch = (HERE / "launch_bridge.bat").read_text(errors="replace")
check("launcher hands to setup when no venv", "Setup Local Research Bridge.bat" in launch)

ps1 = (HERE / "make-desktop-shortcut.ps1").read_text(errors="replace")
check("ps1 uses WScript.Shell", "WScript.Shell" in ps1 and "CreateShortcut" in ps1)
check("ps1 desktop+start menu", "GetFolderPath('Desktop')" in ps1 and "GetFolderPath('Programs')" in ps1)
check("ps1 sets icon+workdir", "muse.ico" in ps1 and "WorkingDirectory" in ps1)
check("ps1 creates Foliowick button", "Foliowick.lnk" in ps1 and "Local Research Bridge.lnk" not in ps1)
check("ps1 json mode", "-Json" in ps1 or "[switch]$Json" in ps1)

launcher = (HERE / "launcher.py").read_text(errors="replace")
check("launcher single-instance mutex", "CreateMutexW" in launcher and "ERROR_ALREADY_EXISTS" in launcher or "183" in launcher)
check("launcher focuses existing", "FindWindowW" in launcher and "SetForegroundWindow" in launcher)
check("launcher port-checked server start kept", "/api/health" in launcher)

# git allowlist ships the new setup files, still blocks private text
for f in ["Setup Local Research Bridge.bat", "launch_bridge.bat",
          "make-desktop-shortcut.ps1", "desktop_shortcut.py",
          "tests/test_desktop_shortcut.py"]:
    check(f"allowlisted {f}", gp.allowlisted(f) is True)
check("private still blocked", gp.allowlisted("data/chats.json") is False
      and gp.private_reason("papers/x.pdf") != "")

# ensure(): creates only when missing, never raises
r = ds.ensure(runner=fake_ok, platform="win32", here=HERE, env={"USERPROFILE": r"C:\Users\test"})
check("ensure creates when missing", r.get("created") is True)
r = ds.ensure(platform="linux")
check("ensure no-op off windows", r.get("supported") is False)
check("cli status exit 0", ds.main(["--status"]) == 0)
setup_cmd = (HERE / "SET UP - CLICK ME FIRST.cmd").read_text(errors="replace")
check("SET UP creates button via python", "desktop_shortcut.py" in setup_cmd and "--create" in setup_cmd)
check("SET UP launches app", "Local Research Bridge.vbs" in setup_cmd)
launcher2 = (HERE / "launcher.py").read_text(errors="replace")
check("launcher ensures button (background, i109)", "desktop_shortcut.ensure" in launcher2)

for _name, _text in ds.SETUP_FILES.items():
    _disk = (HERE / _name).read_bytes().decode("utf-8").replace("\r\n", "\n")
    check(f"setup file matches template {_name}", _disk == _text)

print(f"\n{passed}/{passed + failed} passed")
sys.exit(1 if failed else 0)
