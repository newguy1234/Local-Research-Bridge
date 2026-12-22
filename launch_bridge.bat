@echo off
rem Start Local Research Bridge (or just bring it to the front if it is already
rem running - launcher.py is single-instance and the server start is port-checked).
rem First run with no environment yet? This hands over to the one-click setup.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  call "%~dp0Setup Local Research Bridge.bat"
  exit /b %errorlevel%
)
start "" wscript.exe "%~dp0Local Research Bridge.vbs"
endlocal
