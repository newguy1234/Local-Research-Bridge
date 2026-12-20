"""What differs between Windows and macOS/Linux, in one place: virtual-environment layout, the shell commands run
in, stopping a process tree, checking a pid, keeping the machine awake, and the folder picker."""
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SHELL_NAME = "PowerShell" if IS_WIN else "bash"


# ------------------------------------------------------------------ virtual environments
def venv_bin(env):
    """The folder holding an environment's executables: Scripts on Windows, bin elsewhere."""
    return Path(env) / ("Scripts" if IS_WIN else "bin")


def venv_python(env, windowless=False):
    if IS_WIN:
        return venv_bin(env) / ("pythonw.exe" if windowless else "python.exe")
    return venv_bin(env) / "python"


def is_venv(env):
    return bool(env) and venv_python(env).exists()


def site_packages(env):
    """Lib/site-packages on Windows; lib/pythonX.Y/site-packages elsewhere (the first one found)."""
    if IS_WIN:
        return Path(env) / "Lib" / "site-packages"
    for p in sorted((Path(env) / "lib").glob("python3*/site-packages"), reverse=True):
        return p
    return Path(env) / "lib" / "site-packages"


def python_of(path_to_python):
    """A sibling interpreter for this one (launcher wants the console python, not pythonw)."""
    p = Path(path_to_python)
    return p.with_name("python.exe") if IS_WIN else p


# ------------------------------------------------------------------ shell commands
def shell_argv(cmd):
    """argv that runs one command line in the platform's shell (bash-style && and || work on both)."""
    if IS_WIN:
        import workbench  # ps_compat lives there; imported late to avoid a cycle
        return ["powershell", "-NoProfile", "-Command", workbench.ps_compat(cmd)]
    return [shutil.which("bash") or "/bin/sh", "-c", cmd]


def script_suffix():
    return ".ps1" if IS_WIN else ".sh"


def script_argv(path):
    if IS_WIN:
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path)]
    return [shutil.which("bash") or "/bin/sh", str(path)]


def job_script(cmd):
    """Text of a background-job script that prints the exit code at the end."""
    if IS_WIN:
        return f"$ErrorActionPreference = 'Continue'\n{cmd}\n\"[job finished, exit code $LASTEXITCODE]\"\n"
    return f"{cmd}\necho \"[job finished, exit code $?]\"\n"


def popen_group_kwargs():
    """Start children in their own process group on POSIX, so kill_tree can stop the whole tree."""
    return {"creationflags": CREATE_NO_WINDOW} if IS_WIN else {"start_new_session": True}


def kill_tree(pid):
    """Stop a process and its children."""
    pid = int(pid)
    if IS_WIN:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def pid_alive(pid):
    """Is the process still running? Never signals it."""
    pid = int(pid)
    if IS_WIN:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a finished child that was never waited for is a zombie: not running
        r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return bool(r.stdout.strip()) and not r.stdout.strip().startswith("Z")
    except Exception:
        return True


def list_processes():
    """[{pid, name}] of running processes."""
    try:
        if IS_WIN:
            import json
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process | Select-Object Id, Name | ConvertTo-Json -Compress"],
                                 capture_output=True, text=True, timeout=8, creationflags=CREATE_NO_WINDOW).stdout
            return [{"pid": int(p["Id"]), "name": p["Name"]} for p in json.loads(out or "[]")]
        out = subprocess.run(["ps", "-axo", "pid=,comm="], capture_output=True, text=True, timeout=8).stdout
        procs = []
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                procs.append({"pid": int(parts[0]), "name": os.path.basename(parts[1])})
        return procs
    except Exception:
        return []


# ------------------------------------------------------------------ machine state
_caffeinate = {"p": None}


def keep_awake(on):
    """While a goal runs, the machine may not sleep (the run stops if it sleeps)."""
    try:
        if IS_WIN:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
        elif IS_MAC:
            p = _caffeinate["p"]
            if on and (p is None or p.poll() is not None):
                _caffeinate["p"] = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            elif not on and p is not None and p.poll() is None:
                p.terminate()
                _caffeinate["p"] = None
    except Exception:
        pass


def pick_folder():
    """Ask the user for a folder with the system's own dialog. Returns '' if cancelled."""
    if IS_WIN:
        ps = ("Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; "
              "$f.Description = 'Choose a folder for Local Research Bridge'; $f.ShowNewFolderButton = $false; "
              "$w = New-Object System.Windows.Forms.Form; $w.TopMost = $true; "
              "if ($f.ShowDialog($w) -eq 'OK') { $f.SelectedPath }")
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True, timeout=600)
        return r.stdout.strip()
    if IS_MAC:
        r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose a folder for Local Research Bridge")'],
                           capture_output=True, text=True, timeout=600)
        return r.stdout.strip().rstrip("/") if r.returncode == 0 else ""
    if shutil.which("zenity"):
        r = subprocess.run(["zenity", "--file-selection", "--directory"], capture_output=True, text=True, timeout=600)
        return r.stdout.strip()
    return ""


def browser_channels():
    """Playwright channels to try, in order: the system browser first, then Playwright's own Chromium (None)."""
    return ["msedge", "chrome", None] if IS_WIN else ["chrome", "msedge", None]


# ------------------------------------------------------------------ memory for models
def total_ram_mb():
    try:
        if IS_MAC:
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) / 2**20
        if IS_WIN:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**20
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20
    except Exception:
        pass
    return 0


def mac_gpu_free_mb():
    """Apple Silicon has no separate GPU memory: Metal may use roughly 70% of the unified RAM. Free = that cap minus
    what other programs hold now (free + inactive + speculative + purgeable pages are reclaimable)."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))
        pages = lambda k: int((re.search(rf"{k}:\s+(\d+)", out) or [0, 0])[1])
        reclaimable = (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative") + pages("Pages purgeable")) * page / 2**20
        return max(0, min(reclaimable, total_ram_mb() * 0.70))
    except Exception:
        return 0


def mac_gpu_total_mb():
    return total_ram_mb() * 0.62 if IS_MAC else 0
