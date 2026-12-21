@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem Folder copied from another machine: fix Python paths, saved paths, calibration (portable_setup.py)
if exist "runtime\python312\python.exe" (
  "runtime\python312\python.exe" -B portable_setup.py
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
if not exist ".venv-windows\Scripts\python.exe" (
  echo Khong tim thay moi truong Python cua SkyNex Windows.
  pause
  exit /b 1
)
".venv-windows\Scripts\python.exe" -u skynex_windows.py
pause
