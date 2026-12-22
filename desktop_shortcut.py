"""Create the 'Foliowick' desktop (and Start Menu) shortcut on Windows.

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
NAME = "Foliowick"
LEGACY_NAME = "Local Research Bridge"  # old button kept working; not deleted
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Same logic as make-desktop-shortcut.ps1; AppDir arrives via env to dodge quoting.
PS_CREATE = r"""
$ErrorActionPreference = 'Stop'
try {
  $AppDir = $env:LRB_APP_DIR
  $launcher = Join-Path $AppDir 'Local Research Bridge.vbs'
  if (-not (Test-Path $launcher)) { throw "launcher not found: $launcher" }
  $icon = Join-Path $AppDir 'muse.ico'
  $shell = New-Object -ComObject WScript.Shell
  $made = @()
  foreach ($folder in @([Environment]::GetFolderPath('Desktop'),
                        [Environment]::GetFolderPath('Programs'))) {
    if (-not $folder) { continue }
    $linkPath = Join-Path $folder 'Foliowick.lnk'
    $link = $shell.CreateShortcut($linkPath)
    $link.TargetPath = Join-Path $env:SystemRoot 'System32\wscript.exe'
    $link.Arguments = '"' + $launcher + '"'
    $link.WorkingDirectory = $AppDir
    $link.Description = 'Start Foliowick'
    if (Test-Path $icon) { $link.IconLocation = "$icon,0" }
    $link.Save()
    $made += $linkPath
  }
  @{ ok = $true; path = $made[0]; shortcuts = $made } | ConvertTo-Json -Compress
} catch {
  @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
  exit 1
}
"""


# i085: the setup scripts below are embedded because they were missing from
# the shipped copy (only stubs in a VM copy), so a clean checkout failed
# tests/test_desktop_shortcut.py and a new user had no setup .bat at all.
# ensure() writes any that are missing on first launch; existing files are
# never overwritten, so user edits survive. Once written they are ordinary
# app files: git_publish allowlists them and the next push ships them.
SETUP_FILES = {
    'Setup Local Research Bridge.bat': '@echo off\nrem ============================================================\nrem  Foliowick - one-click setup\nrem  Double-click this file once. It:\nrem    1. checks for Python (uv, py launcher, or python)\nrem    2. creates .venv next to this file and installs packages\nrem    3. puts a "Foliowick" button on your Desktop\nrem       (and in the Start Menu) - use that button from then on\nrem    4. starts the app\nrem  No admin rights needed. Run it again any time to repair.\nrem ============================================================\nsetlocal\ncd /d "%~dp0"\ntitle Foliowick setup\n\necho Setting up Foliowick in:\necho   %CD%\necho.\n\nrem --- 1+2. Python environment ---------------------------------------------\nif exist ".venv\\Scripts\\python.exe" (\n  echo [1/3] Python environment already exists - refreshing packages...\n) else (\n  echo [1/3] Creating Python environment .venv ...\n)\nwhere uv >nul 2>nul\nif %errorlevel%==0 (\n  uv venv .venv -p 3.11 && uv pip install -p .venv\\Scripts\\python.exe -r requirements.txt\n) else (\n  where py >nul 2>nul\n  if %errorlevel%==0 (\n    py -3.11 -m venv .venv || py -3 -m venv .venv\n  ) else (\n    where python >nul 2>nul\n    if %errorlevel%==0 (\n      python -m venv .venv\n    ) else (\n      echo.\n      echo Python was not found. Install Python 3.11 or newer from\n      echo https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^),\n      echo then double-click this setup file again.\n      pause\n      exit /b 1\n    )\n  )\n  if exist ".venv\\Scripts\\python.exe" .venv\\Scripts\\python.exe -m pip install -r requirements.txt\n)\nif not exist ".venv\\Scripts\\python.exe" (\n  echo.\n  echo Setup failed: .venv\\Scripts\\python.exe was not created.\n  echo Check the messages above, then run this file again.\n  pause\n  exit /b 1\n)\n\nrem --- 3. Desktop + Start Menu shortcut ------------------------------------\necho.\necho [2/3] Creating the Desktop button...\npowershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make-desktop-shortcut.ps1" -AppDir "%~dp0."\nif %errorlevel%==0 (\n  echo       Done - look for "Foliowick" on your Desktop.\n) else (\n  echo       Shortcut creation failed ^(see above^). You can still start the\n  echo       app by double-clicking "Local Research Bridge.vbs" in this folder,\n  echo       or use Settings -^> "Create desktop shortcut" once it is running.\n)\n\nrem --- 4. Launch ------------------------------------------------------------\necho.\necho [3/3] Starting Foliowick...\necho       From now on, just double-click the Desktop button.\nstart "" wscript.exe "%~dp0Local Research Bridge.vbs"\nendlocal\n',
    'launch_bridge.bat': '@echo off\nrem Start Local Research Bridge (or just bring it to the front if it is already\nrem running - launcher.py is single-instance and the server start is port-checked).\nrem First run with no environment yet? This hands over to the one-click setup.\nsetlocal\ncd /d "%~dp0"\nif not exist ".venv\\Scripts\\pythonw.exe" (\n  call "%~dp0Setup Local Research Bridge.bat"\n  exit /b %errorlevel%\n)\nstart "" wscript.exe "%~dp0Local Research Bridge.vbs"\nendlocal\n',
    'make-desktop-shortcut.ps1': '# Creates the "Foliowick" shortcut on the Desktop and in the Start Menu.\n# No admin rights needed. Idempotent: run it again any time to repair the shortcut.\n#   powershell -ExecutionPolicy Bypass -File make-desktop-shortcut.ps1 [-AppDir <folder>] [-Json]\nparam(\n    [string]$AppDir = $PSScriptRoot,\n    [switch]$Json\n)\n$ErrorActionPreference = \'Stop\'\ntry {\n    if (-not $AppDir) { $AppDir = (Get-Location).Path }\n    $AppDir = (Resolve-Path $AppDir).Path\n    $launcher = Join-Path $AppDir \'Local Research Bridge.vbs\'\n    if (-not (Test-Path $launcher)) { throw "launcher not found: $launcher" }\n    $icon = Join-Path $AppDir \'muse.ico\'\n    $shell = New-Object -ComObject WScript.Shell\n    $made = @()\n    foreach ($folder in @([Environment]::GetFolderPath(\'Desktop\'),\n                          (Join-Path ([Environment]::GetFolderPath(\'Programs\')) \'\'))) {\n        if (-not $folder) { continue }\n        $linkPath = Join-Path $folder \'Foliowick.lnk\'\n        $link = $shell.CreateShortcut($linkPath)\n        $link.TargetPath = Join-Path $env:SystemRoot \'System32\\wscript.exe\'\n        $link.Arguments = \'"\' + $launcher + \'"\'\n        $link.WorkingDirectory = $AppDir\n        $link.Description = \'Start Foliowick\'\n        if (Test-Path $icon) { $link.IconLocation = "$icon,0" }\n        $link.Save()\n        $made += $linkPath\n    }\n    if ($Json) {\n        @{ ok = $true; path = $made[0]; shortcuts = $made } | ConvertTo-Json -Compress\n    } else {\n        $made | ForEach-Object { Write-Host "Shortcut created: $_" }\n    }\n} catch {\n    if ($Json) {\n        @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress\n    } else {\n        Write-Host "Could not create the shortcut: $($_.Exception.Message)"\n    }\n    exit 1\n}\n',
    'SET UP - CLICK ME FIRST.cmd': '@echo off\nrem ============================================================\nrem  Foliowick - one-click setup\nrem  Double-click this file once. It:\nrem    1. checks for Python (uv, py launcher, or python)\nrem    2. creates .venv next to this file and installs packages\nrem    3. puts a "Foliowick" button on your Desktop\nrem       (and in the Start Menu) - use that button from then on\nrem    4. starts the app\nrem  No admin rights needed. Run it again any time to repair.\nrem ============================================================\nsetlocal\ncd /d "%~dp0"\ntitle Foliowick setup\n\necho Setting up Foliowick in:\necho   %CD%\necho.\n\nrem --- 1+2. Python environment ---------------------------------------------\nif exist ".venv\\Scripts\\python.exe" (\n  echo [1/3] Python environment already exists - refreshing packages...\n) else (\n  echo [1/3] Creating Python environment .venv ...\n)\nwhere uv >nul 2>nul\nif %errorlevel%==0 (\n  uv venv .venv -p 3.11 && uv pip install -p .venv\\Scripts\\python.exe -r requirements.txt\n) else (\n  where py >nul 2>nul\n  if %errorlevel%==0 (\n    py -3.11 -m venv .venv || py -3 -m venv .venv\n  ) else (\n    where python >nul 2>nul\n    if %errorlevel%==0 (\n      python -m venv .venv\n    ) else (\n      echo.\n      echo Python was not found. Install Python 3.11 or newer from\n      echo https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^),\n      echo then double-click this setup file again.\n      pause\n      exit /b 1\n    )\n  )\n  if exist ".venv\\Scripts\\python.exe" .venv\\Scripts\\python.exe -m pip install -r requirements.txt\n)\nif not exist ".venv\\Scripts\\python.exe" (\n  echo.\n  echo Setup failed: .venv\\Scripts\\python.exe was not created.\n  echo Check the messages above, then run this file again.\n  pause\n  exit /b 1\n)\n\nrem --- 3. Desktop + Start Menu shortcut ------------------------------------\necho.\necho [2/3] Creating the Desktop button...\n".venv\\Scripts\\python.exe" "%~dp0desktop_shortcut.py" --create\nif %errorlevel%==0 (\n  echo       Done - look for "Foliowick" on your Desktop.\n) else (\n  echo       Shortcut creation failed ^(see above^). You can still start the\n  echo       app by double-clicking "Local Research Bridge.vbs" in this folder,\n  echo       or use Settings -^> "Create desktop shortcut" once it is running.\n)\n\nrem --- 4. Launch ------------------------------------------------------------\necho.\necho [3/3] Starting Foliowick...\necho       From now on, just double-click the Desktop button.\nstart "" wscript.exe "%~dp0Local Research Bridge.vbs"\nendlocal\n',
}


def write_setup_files(here=None):
    """Create missing setup scripts next to the app (i085). Missing-only:
    an existing file is left exactly as it is. Returns {written, present}."""
    here = Path(here) if here else HERE
    written, present = [], []
    for name, text in SETUP_FILES.items():
        p = here / name
        if p.exists():
            present.append(name)
            continue
        p.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))  # CRLF for .bat/.cmd/.ps1
        written.append(name)
    return {"written": written, "present": present}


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


def shortcut_icon_stale(env=None):
    """True when the Desktop .lnk exists but does not reference muse.ico.

    Reads the raw .lnk bytes (UTF-16LE paths) - no COM needed. A stale
    bridge.ico reference keeps showing the old cached icon even after
    bridge.ico itself is regenerated, so ensure() rewrites the shortcut.
    """
    p = shortcut_path(env)
    try:
        data = p.read_bytes()
    except Exception:
        return False
    return "muse.ico".encode("utf-16-le") not in data and b"muse.ico" not in data


def status(env=None, platform=None):
    platform = sys.platform if platform is None else platform
    p = shortcut_path(env)
    return {"ok": True, "supported": platform.startswith("win"),
            "exists": p.exists(), "path": str(p), "name": NAME,
            "icon_stale": shortcut_icon_stale(env) if p.exists() else False}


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
        try:
            write_setup_files(here)  # i085: missing setup .bat/.ps1 reappear
        except Exception:
            pass  # shortcut creation below still gets its chance
        if st["exists"] and not shortcut_icon_stale(env=env):
            return {**st, "created": False}
        # Existing shortcut with old icon (e.g. bridge.ico / Anthropic
        # starburst in Windows cache): rewrite it so IconLocation points at
        # muse.ico. A new icon filename busts the Explorer icon cache.
        r = create(runner=runner, env=env, platform=platform, here=here)
        return {**r, "created": bool(r.get("ok"))}
    except Exception as e:
        return {"ok": False, "error": str(e), "created": False}


def main(argv=None):
    """CLI used by SET UP - CLICK ME FIRST.cmd: --create (default) / --status.
    Prints one JSON line; exit 0 only when the button exists afterwards."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--write-setup-files" in argv:
        r = {"ok": True, **write_setup_files()}
        print(json.dumps(r))
        return 0
    r = status() if "--status" in argv else create()
    print(json.dumps(r))
    return 0 if r.get("ok") and (r.get("exists") or "--status" in argv) else 1


if __name__ == "__main__":
    sys.exit(main())
