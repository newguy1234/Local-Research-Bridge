"""SET UP helper (i031): create the Desktop button, then launch the app.

SET UP - CLICK ME FIRST.cmd calls desktop_shortcut.py directly; this file is
the same flow for anyone who runs Python instead:
    .venv\\Scripts\\python.exe SET_UP.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import desktop_shortcut  # noqa: E402


def main():
    r = desktop_shortcut.create()
    print("Desktop button:", r.get("path") if r.get("ok") else "FAILED - " + str(r.get("error")))
    if sys.platform.startswith("win"):
        subprocess.Popen(["wscript.exe", str(HERE / "Local Research Bridge.vbs")], cwd=str(HERE))
    else:
        subprocess.Popen([sys.executable, str(HERE / "launcher.py")], cwd=str(HERE))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
