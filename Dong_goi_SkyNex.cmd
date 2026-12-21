@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem Pack SkyNex (code, 3D simulator, Python, settings, calibration) into one .zip to carry to another machine.
set "PY=.venv-windows\Scripts\python.exe"
if exist "runtime\python312\python.exe" set "PY=runtime\python312\python.exe"
"%PY%" -B pack_skynex.py %*
pause
