@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Qwen3-ASR to SRT
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"

if not exist ".venv\Scripts\python.exe" (
  echo .venv not found. Double-click setup.cmd first.
  pause
  exit /b 1
)

rem Scan only the folder this run.cmd is in (no subfolders) for video/audio files.
set PYTHONUTF8=1
".venv\Scripts\python.exe" qwen_asr_srt.py "%~dp0."
echo.
echo Exit code: %errorlevel%   (full log: run_log.txt)
pause
