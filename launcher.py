"""Desktop launcher: start the bridge server if it is not running, then open it in its own native app window
(pywebview on Microsoft's WebView2; no browser). With --headless it only starts the server (used by timers)."""
import ctypes
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = f"http://127.0.0.1:{os.environ.get('BRIDGE_PORT', '8790')}"


def up():
    try:
        urllib.request.urlopen(URL + "/api/status", timeout=3)
        return True
    except Exception:
        return False


if not up():
    log = open(HERE / "bridge.log", "a", encoding="utf-8")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    py = Path(sys.executable).with_name("python.exe")
    env = dict(os.environ, BRIDGE_HEADLESS="1" if "--headless" in sys.argv else "0")
    subprocess.Popen([str(py), str(HERE / "app.py")], cwd=str(HERE), stdout=log, stderr=log, creationflags=flags, env=env)
    for _ in range(60):
        if up():
            break
        time.sleep(0.5)
if "--headless" in sys.argv:
    sys.exit(0)

try:  # own taskbar entry and icon instead of python's
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LocalResearchBridge.App")
except Exception:
    pass
import webview  # noqa: E402

webview.create_window("Local Research Bridge", URL, width=1320, height=900, min_size=(900, 600), background_color="#1a1a19")
webview.start(icon=str(HERE / "bridge.ico"), private_mode=False, storage_path=str(HERE / "data" / "webview"))
