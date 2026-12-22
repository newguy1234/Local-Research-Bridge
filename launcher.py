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

# i031: launching the app (re)creates the Desktop button if it is missing, so
# setup never leaves the user without a way back in. Best-effort, never blocks.
try:  # i109: shortcut repair can shell out to PowerShell; never block the window on it
    import threading
    import desktop_shortcut
    threading.Thread(target=desktop_shortcut.ensure, daemon=True).start()
except Exception:
    pass


def up():
    try:  # i109: /api/health is liveness-only; /api/status shells out to PowerShell + nvidia-smi
        urllib.request.urlopen(URL + "/api/health", timeout=0.5)
        return True
    except Exception:
        try:  # older server without /api/health
            urllib.request.urlopen(URL + "/api/status", timeout=0.5)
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
    for _ in range(300):
        if up():
            break
        time.sleep(0.1)
if "--headless" in sys.argv:
    sys.exit(0)

# Single instance (i031): double-clicking the desktop button again brings the
# existing window to the front instead of opening a second one. The server
# start above is already port-checked, so no second server either way.
# i111: a crashed/hung launcher can hold the mutex with no window; the old
# code then exited silently on every desktop click. Now: if a window exists,
# raise it; if the mutex exists but no window appears after a short wait,
# log it and open anyway under a fresh mutex name (zombie keeps the old one).
def _log(msg):
    try:
        with open(HERE / "bridge.log", "a", encoding="utf-8") as f:
            f.write(f"launcher: {msg}\n")
    except Exception:
        pass

def _find_window():
    return (ctypes.windll.user32.FindWindowW(None, "Foliowick")
            or ctypes.windll.user32.FindWindowW(None, "Local Research Bridge"))

_mutex = None
try:
    hwnd = _find_window()
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        ctypes.windll.user32.SetForegroundWindow(hwnd)
        sys.exit(0)
    _mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "LocalResearchBridge.Launcher")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        for _ in range(20):  # owner may still be creating its window
            time.sleep(0.1)
            hwnd = _find_window()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)
                ctypes.windll.user32.SetForegroundWindow(hwnd)
                sys.exit(0)
        _log("stale single-instance mutex with no window; opening anyway")
        _mutex = ctypes.windll.kernel32.CreateMutexW(
            None, False, f"LocalResearchBridge.Launcher.{os.getpid()}")
except SystemExit:
    raise
except Exception as e:
    _log(f"single-instance check failed ({e}); opening normally")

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


webview.create_window("Foliowick", URL, width=1320, height=900, min_size=(900, 600), background_color="#1a1a19",
                      js_api=Api())
try:
    webview.start(icon=str(HERE / "muse.ico"), private_mode=False, storage_path=str(HERE / "data" / "webview"))
except Exception as e:  # never die silently on a desktop click
    _log(f"native window failed ({e}); opening in browser")
    import webbrowser
    webbrowser.open(URL)
