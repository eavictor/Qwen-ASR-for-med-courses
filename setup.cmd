@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Qwen3-ASR setup

echo ============================================================
echo  Qwen3-ASR SRT tool - one-click setup (Windows on Arm / RTX Spark)
echo ============================================================
echo.

rem ---------- 0. NVIDIA driver must be present (GPU is required) ----------
where nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo [ERROR] nvidia-smi not found. Install the RTX Spark NVIDIA driver and
  echo         CUDA Toolkit 13.4.2+ first, then run setup.cmd again.
  goto :fail
)
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || goto :fail

rem ---------- 1. Find native ARM64 Python (3.15 first, then 3.14 / 3.13) ----------
set "PY="
for %%V in (315 314 313) do if not defined PY (
  if exist "%LOCALAPPDATA%\Programs\Python\Python%%V-arm64\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python%%V-arm64\python.exe"
)
for %%V in (315 314 313) do if not defined PY (
  if exist "%ProgramFiles%\Python%%V-arm64\python.exe" set "PY=%ProgramFiles%\Python%%V-arm64\python.exe"
)
for %%T in (3.15-arm64 3.14-arm64 3.13-arm64) do if not defined PY (
  py -V:%%T -c "import sys" >nul 2>&1 && for /f "delims=" %%I in ('py -V:%%T -c "import sys;print(sys.executable)"') do set "PY=%%I"
)
if not defined PY (
  for /f "delims=" %%I in ('python -c "import sys,platform;print(sys.executable if platform.machine().upper()=='ARM64' else '')" 2^>nul') do set "PY=%%I"
)
if not defined PY (
  echo [ERROR] No native ARM64 Python 3.13-3.15 found.
  echo Install the Windows ARM64 Python from python.org, then run setup.cmd again.
  goto :fail
)
"%PY%" -c "import platform,sys; assert platform.machine().upper()=='ARM64', platform.machine(); assert (3,11)<=sys.version_info[:2]<=(3,15), sys.version; print('[1/6] Python', sys.version.split()[0], platform.machine(), sys.executable)" || (
  echo [ERROR] Need native ARM64 Python 3.11-3.15 for NVIDIA CUDA PyTorch.
  goto :fail
)

rem PyTorch version that has a CUDA win_arm64 wheel for this Python
for /f "delims=" %%I in ('call "%PY%" -c "import sys;print('2.15.0+cu134' if sys.version_info[:2]>=(3,15) else '2.14.0+cu134')"') do set "TORCHVER=%%I"

rem ---------- 2. ffmpeg ----------
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo [2/6] ffmpeg not found, installing with winget...
  winget install -e --id Gyan.FFmpeg --scope user --accept-package-agreements --accept-source-agreements
)
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo [WARN] ffmpeg still not on PATH. Close this window and run setup.cmd again,
  echo        or install ffmpeg manually. Continuing with the rest of setup.
) else (
  echo [2/6] ffmpeg OK
)

rem ---------- 3. venv ----------
if not exist ".venv\Scripts\python.exe" (
  echo [3/6] Creating .venv ...
  "%PY%" -m venv .venv || goto :fail
) else (
  echo [3/6] .venv already exists, reusing
)
set "VPY=%~dp0.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip || goto :fail

rem ---------- 4. PyTorch CUDA (NVIDIA Windows ARM64 build) ----------
echo [4/6] Installing PyTorch %TORCHVER% from NVIDIA index ...
"%VPY%" -m pip install "torch==%TORCHVER%" --extra-index-url https://pypi.nvidia.com/nvtorch_oot/ || goto :fail

rem ---------- 5. Other packages ----------
echo [5/6] Installing transformers / qwen-asr / opencc ...
"%VPY%" -m pip install -r requirements.txt || goto :fail
rem qwen-asr without deps: its librosa/nagisa/gradio deps have no ARM64 wheels and are not needed here
"%VPY%" -m pip install --no-deps qwen-asr || goto :fail

"%VPY%" -c "import torch; print('   torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); assert '+cu' in torch.__version__, 'torch was replaced by a CPU build'" || goto :fail
"%VPY%" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; x=torch.randn(2048,2048,device='cuda',dtype=torch.bfloat16); y=(x@x).float().sum().item(); torch.cuda.synchronize(); print('   GPU test OK on', torch.cuda.get_device_name(0))" || (
  echo [ERROR] PyTorch cannot use the GPU. Check the RTX Spark driver and CUDA Toolkit 13.4.2+.
  goto :fail
)

rem ---------- 6. Download models from Hugging Face ----------
echo [6/6] Downloading models to .\models ^(about 3.6 GB the first time^) ...
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
"%VPY%" -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-ASR-1.7B', local_dir='models/Qwen3-ASR-1.7B'); s('Qwen/Qwen3-ForcedAligner-0.6B', local_dir='models/Qwen3-ForcedAligner-0.6B'); print('   models OK')" || goto :fail

"%VPY%" -c "import qwen_asr_srt; print('   script import OK')" || goto :fail

echo.
echo ============================================================
echo  Setup done. To transcribe: put video or audio files next to run.cmd and double-click it
echo ============================================================
pause
exit /b 0

:fail
echo.
echo ************ SETUP FAILED - see the error above ************
pause
exit /b 1
