@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem Lay ban moi tu GitHub (neu co), roi goi lai chinh file nay vi no cung co the vua duoc thay.
if not "%~1"=="--da-kiem-tra" (
  chcp 65001 >nul
  if exist "runtime\python312\python.exe" "runtime\python312\python.exe" -B update_vista.py --auto
  call "%~f0" --da-kiem-tra
  exit /b
)
rem Folder copied from another machine: fix Python paths, saved paths, calibration (portable_setup.py)
if exist "runtime\python312\python.exe" (
  "runtime\python312\python.exe" -B portable_setup.py
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
if not exist ".venv-windows\Scripts\python.exe" (
  echo Khong tim thay moi truong Python cua VISTA Windows.
  pause
  exit /b 1
)
".venv-windows\Scripts\python.exe" -u vista_windows.py
pause
