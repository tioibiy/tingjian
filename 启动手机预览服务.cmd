@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
".venv-analysis\Scripts\python.exe" -u wechat\launch.py --phone
if errorlevel 1 pause
