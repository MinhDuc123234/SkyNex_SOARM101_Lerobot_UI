@echo off
rem SkyNex: cai day du moi truong tu ma nguon GitHub (Python 3.12, server, simulator 3D).
rem   Cai_dat_SkyNex.cmd        -> tu chon: co card NVIDIA thi torch CUDA 13.0, khong co thi ban CPU
rem   Cai_dat_SkyNex.cmd cuda   -> luon dung torch CUDA 13.0
rem   Cai_dat_SkyNex.cmd cpu    -> luon dung torch ban CPU
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VIRTUAL_ENV="
set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
set "MODE=%~1"
if not defined MODE (
  where nvidia-smi >nul 2>nul
  if errorlevel 1 set "MODE=cpu"
)
if /i "%MODE%"=="cpu" set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"

echo [1/6] Kiem tra uv...
where uv >nul 2>nul
if errorlevel 1 (
  echo Dang cai uv - trinh quan ly Python...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul || goto :fail

echo [2/6] Python 3.12...
uv python install 3.12 --no-bin || goto :fail
if not exist "runtime\python312\python.exe" (
  for /f "delims=" %%p in ('uv python find 3.12 --managed-python --system') do set "UVPY=%%~dpp"
  call robocopy "%%UVPY%%." "runtime\python312" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
  if not exist "runtime\python312\python.exe" goto :fail
)
set "PY=%CD%\runtime\python312\python.exe"

echo [3/6] Moi truong server (.venv-windows)...
if not exist ".venv-windows\Scripts\python.exe" uv venv ".venv-windows" --python "%PY%" || goto :fail
echo [4/6] Thu vien server (torch tu %TORCH_INDEX%, co the tai vai GB)...
uv pip install --python ".venv-windows\Scripts\python.exe" torch==2.13.0 torchvision==0.28.0 --index-url %TORCH_INDEX% || goto :fail
uv pip install --python ".venv-windows\Scripts\python.exe" -r requirements-portable.txt || goto :fail

echo [5/6] Moi truong simulator 3D (stimulate\stimulate\venv)...
if not exist "stimulate\stimulate\venv\Scripts\python.exe" uv venv "stimulate\stimulate\venv" --python "%PY%" || goto :fail
uv pip install --python "stimulate\stimulate\venv\Scripts\python.exe" torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu || goto :fail
uv pip install --python "stimulate\stimulate\venv\Scripts\python.exe" -r stimulate\requirements-sim.txt || goto :fail
rem YOLO cua GLF-ACT: --no-deps de khong cai them opencv-python de len ban headless
uv pip install --python "stimulate\stimulate\venv\Scripts\python.exe" --no-deps ultralytics==8.4.254 || goto :fail

echo [6/6] Kiem tra...
".venv-windows\Scripts\python.exe" -c "import torch, lerobot; print('  server OK  torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| lerobot', lerobot.__version__)" || goto :fail
set "PYTHONPATH=%CD%\stimulate\stimulate\venv\Lib\site-packages"
"%PY%" -c "import mujoco, lerobot, cv2; from ultralytics import YOLO; YOLO('models/builtin/yolo/lamp.pt'); YOLO('models/builtin/yolo/hole.pt'); print('  simulator OK  mujoco', mujoco.__version__, '| lerobot', lerobot.__version__)" || goto :fail
set "PYTHONPATH="
"%PY%" -B update_skynex.py --mark-installed || goto :fail
echo.
echo Xong. Bam dup Mo_SkyNex_Windows.cmd de mo SkyNex.
if not defined SKYNEX_NO_PAUSE pause
exit /b 0

:fail
echo.
echo Cai dat loi o buoc tren. Kiem tra mang / dung luong o dia roi chay lai (cac buoc da xong se bo qua).
if not defined SKYNEX_NO_PAUSE pause
exit /b 1
