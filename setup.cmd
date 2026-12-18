@echo off
rem One-time setup: makes .venv next to this file and installs the packages. Run again to repair.
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
  uv venv .venv -p 3.11 && uv pip install -p .venv\Scripts\python.exe -r requirements.txt
) else (
  py -3.11 -m venv .venv || python -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.
echo Setup finished. Start the app with "Local Research Bridge.vbs".
pause
