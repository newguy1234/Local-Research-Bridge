"""The cross-platform layer on the machine it runs on: PowerShell on Windows, bash on macOS/Linux.
Run in CI on windows-latest and macos-latest, so both paths are tested on real machines."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import platform_util as plat
import workbench


def test_one_shot_commands():
    r = subprocess.run(plat.shell_argv("echo hello && echo world"), capture_output=True, text=True, timeout=60, **plat.popen_group_kwargs())
    assert "hello" in r.stdout and "world" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(plat.shell_argv("exit 3 || echo recovered"), capture_output=True, text=True, timeout=60)
    assert "recovered" in r.stdout or r.returncode == 3, r.stdout + r.stderr


def test_persistent_shell_keeps_state():
    d = tempfile.mkdtemp()
    sh = workbench.Shell(d, dict(os.environ))
    try:
        out, done, status = sh.run("cd ..", 60)
        assert done, out
        out, done, status = sh.run("echo marker-$((1+1))" if not plat.IS_WIN else "echo \"marker-$(1+1)\"", 60)
        assert done and "marker-2" in out, (out, status)
        assert Path(status.split(" ", 1)[1]).resolve() == Path(d).resolve().parent, status
        out, done, status = sh.run("exit 0" if False else ("false" if not plat.IS_WIN else "cmd /c exit 5"), 60)
        assert done and status.split(" ")[0] != "0", status
    finally:
        sh.kill()


def test_background_job_and_kill_tree():
    d = Path(tempfile.mkdtemp())
    script = d / ("job" + plat.script_suffix())
    loop = "Start-Sleep 60" if plat.IS_WIN else "sleep 60"
    script.write_text(plat.job_script(loop), encoding="utf-8-sig" if plat.IS_WIN else "utf-8")
    p = subprocess.Popen(plat.script_argv(script), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **plat.popen_group_kwargs())
    time.sleep(2)
    assert plat.pid_alive(p.pid)
    plat.kill_tree(p.pid)
    for _ in range(40):
        if p.poll() is not None:
            break
        time.sleep(0.25)
    assert p.poll() is not None


def test_job_exit_code_reported():
    d = Path(tempfile.mkdtemp())
    script = d / ("ok" + plat.script_suffix())
    script.write_text(plat.job_script("echo done-ok"), encoding="utf-8-sig" if plat.IS_WIN else "utf-8")
    r = subprocess.run(plat.script_argv(script), capture_output=True, text=True, timeout=60)
    assert "done-ok" in r.stdout and "exit code" in r.stdout, r.stdout + r.stderr


def test_machine_info():
    assert plat.total_ram_mb() > 500
    procs = plat.list_processes()
    assert len(procs) > 3, procs[:3]
    assert plat.is_venv(Path(sys.prefix)) or sys.prefix == sys.base_prefix  # either is fine; must not raise
    assert plat.venv_python(Path(sys.prefix)).name.startswith("python")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all passed")
