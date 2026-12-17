@echo off
chcp 65001 >nul
cd /d "%~dp0bird-call-lab"
set "BIRDCALL_PYTHON=..\.venv-analysis\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "BIRDCALL_PYTHON=.venv\Scripts\python.exe"
"%BIRDCALL_PYTHON%" tools\launch.py --soundscape
if errorlevel 1 pause
