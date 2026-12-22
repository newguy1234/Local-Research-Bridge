@echo off
rem ============================================================
rem  Foliowick - one-click setup
rem  Double-click this file once. It:
rem    1. checks for Python (uv, py launcher, or python)
rem    2. creates .venv next to this file and installs packages
rem    3. puts a "Foliowick" button on your Desktop
rem       (and in the Start Menu) - use that button from then on
rem    4. starts the app
rem  No admin rights needed. Run it again any time to repair.
rem ============================================================
setlocal
cd /d "%~dp0"
title Foliowick setup

echo Setting up Foliowick in:
echo   %CD%
echo.

rem --- 1+2. Python environment ---------------------------------------------
if exist ".venv\Scripts\python.exe" (
  echo [1/3] Python environment already exists - refreshing packages...
) else (
  echo [1/3] Creating Python environment .venv ...
)
where uv >nul 2>nul
if %errorlevel%==0 (
  uv venv .venv -p 3.11 && uv pip install -p .venv\Scripts\python.exe -r requirements.txt
) else (
  where py >nul 2>nul
  if %errorlevel%==0 (
    py -3.11 -m venv .venv || py -3 -m venv .venv
  ) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
      python -m venv .venv
    ) else (
      echo.
      echo Python was not found. Install Python 3.11 or newer from
      echo https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^),
      echo then double-click this setup file again.
      pause
      exit /b 1
    )
  )
  if exist ".venv\Scripts\python.exe" .venv\Scripts\python.exe -m pip install -r requirements.txt
)
if not exist ".venv\Scripts\python.exe" (
  echo.
  echo Setup failed: .venv\Scripts\python.exe was not created.
  echo Check the messages above, then run this file again.
  pause
  exit /b 1
)

rem --- 3. Desktop + Start Menu shortcut ------------------------------------
echo.
echo [2/3] Creating the Desktop button...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make-desktop-shortcut.ps1" -AppDir "%~dp0."
if %errorlevel%==0 (
  echo       Done - look for "Foliowick" on your Desktop.
) else (
  echo       Shortcut creation failed ^(see above^). You can still start the
  echo       app by double-clicking "Local Research Bridge.vbs" in this folder,
  echo       or use Settings -^> "Create desktop shortcut" once it is running.
)

rem --- 4. Launch ------------------------------------------------------------
echo.
echo [3/3] Starting Foliowick...
echo       From now on, just double-click the Desktop button.
start "" wscript.exe "%~dp0Local Research Bridge.vbs"
endlocal
