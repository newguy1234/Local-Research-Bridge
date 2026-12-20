"""Desktop launcher: start the bridge server if it is not running, then open it in its own native app window
(pywebview on Microsoft's WebView2; no browser). With --headless it only starts the server (used by timers)."""
import ctypes
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import platform_util as plat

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
    py = plat.python_of(sys.executable)
    env = dict(os.environ, BRIDGE_HEADLESS="1" if "--headless" in sys.argv else "0")
    if plat.IS_WIN:
        # No DETACHED_PROCESS: with it the venv's python.exe redirector has no console, so the real interpreter
        # it starts gets a new, visible one (an empty Windows Terminal). CREATE_NO_WINDOW alone gives the server
        # a windowless console that its own children (python, PowerShell) share.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        subprocess.Popen([str(py), str(HERE / "app.py")], cwd=str(HERE), stdout=log, stderr=log, creationflags=flags, env=env)
    else:  # its own session, so it keeps running after this window closes
        subprocess.Popen([str(py), str(HERE / "app.py")], cwd=str(HERE), stdout=log, stderr=log, start_new_session=True, env=env)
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
try:
    import webview  # noqa: E402
except ImportError:  # no native window toolkit (e.g. pyobjc missing on macOS): use the default browser
    import webbrowser
    webbrowser.open(URL)
    sys.exit(0)

class Api:
    """Called from the page as window.pywebview.api.*. The folder dialog belongs to this window, so it opens in
    front of it; the server's own dialog (a background process) opens behind other windows on Windows."""

    def pick_folder(self):
        r = webview.windows[0].create_file_dialog(webview.FileDialog.FOLDER)
        return r[0] if r else ""


webview.create_window("Local Research Bridge", URL, width=1320, height=900, min_size=(900, 600), background_color="#1a1a19",
                      js_api=Api())
webview.start(icon=str(HERE / "bridge.ico"), private_mode=False, storage_path=str(HERE / "data" / "webview"))
