@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHON=python"
if exist ".venv-analysis\Scripts\python.exe" set "PYTHON=.venv-analysis\Scripts\python.exe"
"%PYTHON%" -u wechat\launch.py --offline
pause
