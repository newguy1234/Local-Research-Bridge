"""Create the 'Local Research Bridge' desktop (and Start Menu) shortcut on Windows.

One mechanism, three callers: `Setup Local Research Bridge.bat` (first run, before
anything is downloaded), Settings -> "Create desktop shortcut", and the first-run
banner. The .lnk writing is WScript.Shell via PowerShell (no admin rights needed),
embedded here so the Settings button works even before setup has run;
make-desktop-shortcut.ps1 is the same logic as a standalone script for setup.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Local Research Bridge"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Same logic as make-desktop-shortcut.ps1; AppDir arrives via env to dodge quoting.
PS_CREATE = r"""
$ErrorActionPreference = 'Stop'
try {
  $AppDir = $env:LRB_APP_DIR
  $launcher = Join-Path $AppDir 'Local Research Bridge.vbs'
  if (-not (Test-Path $launcher)) { throw "launcher not found: $launcher" }
  $icon = Join-Path $AppDir 'bridge.ico'
  $shell = New-Object -ComObject WScript.Shell
  $made = @()
  foreach ($folder in @([Environment]::GetFolderPath('Desktop'),
                        [Environment]::GetFolderPath('Programs'))) {
    if (-not $folder) { continue }
    $linkPath = Join-Path $folder 'Local Research Bridge.lnk'
    $link = $shell.CreateShortcut($linkPath)
    $link.TargetPath = Join-Path $env:SystemRoot 'System32\wscript.exe'
    $link.Arguments = '"' + $launcher + '"'
    $link.WorkingDirectory = $AppDir
    $link.Description = 'Start Local Research Bridge'
    if (Test-Path $icon) { $link.IconLocation = $icon }
    $link.Save()
    $made += $linkPath
  }
  @{ ok = $true; path = $made[0]; shortcuts = $made } | ConvertTo-Json -Compress
} catch {
  @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
  exit 1
}
"""


def desktop_dir(env=None):
    """The user's visible Desktop folder. On Windows read the shell-folder
    registry value so OneDrive-redirected Desktops resolve to the folder the
    user actually sees (matching [Environment]::GetFolderPath('Desktop') in
    the PowerShell creator); fall back to %USERPROFILE%\\Desktop."""
    if env is None and sys.platform.startswith("win"):
        try:
            import winreg
            key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                raw, _ = winreg.QueryValueEx(k, "Desktop")
            return Path(os.path.expandvars(raw))
        except Exception:
            pass
    env = os.environ if env is None else env
    profile = env.get("USERPROFILE") or str(Path.home())
    return Path(profile) / "Desktop"


def shortcut_path(env=None):
    return desktop_dir(env) / (NAME + ".lnk")


def status(env=None, platform=None):
    platform = sys.platform if platform is None else platform
    p = shortcut_path(env)
    return {"ok": True, "supported": platform.startswith("win"),
            "exists": p.exists(), "path": str(p), "name": NAME}


def create(runner=None, env=None, platform=None, here=None):
    """Create/refresh the shortcut. Idempotent: running it again just rewrites the .lnk."""
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        return {"ok": False, "error": "desktop shortcuts are Windows-only; on macOS run ./make-mac-app.sh"}
    here = Path(here) if here else HERE
    runner = runner or subprocess.run
    try:
        r = runner(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-Command", PS_CREATE],
                   capture_output=True, text=True, timeout=60,
                   creationflags=CREATE_NO_WINDOW,
                   env=dict(os.environ, LRB_APP_DIR=str(here)))
    except Exception as e:  # powershell missing/blocked: say so, never fake success
        return {"ok": False, "error": f"could not run PowerShell: {e}"}
    out = (r.stdout or "").strip()
    try:
        result = json.loads(out.splitlines()[-1]) if out else {}
    except Exception:
        result = {}
    if r.returncode or not result.get("ok"):
        return {"ok": False, "error": result.get("error") or (r.stderr or out or "shortcut creation failed").strip()}
    result.setdefault("path", str(shortcut_path(env)))
    result["exists"] = Path(result["path"]).exists() if env is None else True
    return result


def ensure(runner=None, env=None, platform=None, here=None):
    """Create the Desktop + Start Menu button if it is missing. Called on app
    and launcher startup so the button appears even when setup was run before
    this feature existed. Never raises; returns a status dict."""
    try:
        st = status(env=env, platform=platform)
        if not st["supported"]:
            return st
        if st["exists"]:
            return {**st, "created": False}
        r = create(runner=runner, env=env, platform=platform, here=here)
        return {**r, "created": bool(r.get("ok"))}
    except Exception as e:
        return {"ok": False, "error": str(e), "created": False}


def main(argv=None):
    """CLI used by SET UP - CLICK ME FIRST.cmd: --create (default) / --status.
    Prints one JSON line; exit 0 only when the button exists afterwards."""
    argv = list(sys.argv[1:] if argv is None else argv)
    r = status() if "--status" in argv else create()
    print(json.dumps(r))
    return 0 if r.get("ok") and (r.get("exists") or "--status" in argv) else 1


if __name__ == "__main__":
    sys.exit(main())
