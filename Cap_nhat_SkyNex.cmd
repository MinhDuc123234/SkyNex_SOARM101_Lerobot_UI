@echo off
rem SkyNex: tai ban moi nhat tu GitHub ve thu muc nay (khong can git clone lai).
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
set "PY=runtime\python312\python.exe"
if not exist "%PY%" set "PY=.venv-windows\Scripts\python.exe"
if not exist "%PY%" (
  echo Chua cai SkyNex tren may nay. Hay bam dup Cai_dat_SkyNex.cmd truoc.
  pause
  exit /b 1
)
rem Ca khoi trong ngoac duoc doc het truoc khi chay, vi file nay co the bi thay bang ban moi.
(
  "%PY%" -B update_skynex.py %*
  pause
  exit /b
)
