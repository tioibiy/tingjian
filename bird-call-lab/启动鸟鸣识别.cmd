@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "BIRDCALL_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%BIRDCALL_PYTHON%" set "BIRDCALL_PYTHON=%~dp0..\.venv-analysis\Scripts\python.exe"
if not exist "%BIRDCALL_PYTHON%" (
  echo 未找到项目 Python 环境，请先查看 ..\docs\源码范围.md。
  pause
  exit /b 1
)
echo 鸟鸣识别工作台：http://127.0.0.1:8767
echo 将打开工作台；若本窗口启动服务，按 Ctrl+C 停止。
"%BIRDCALL_PYTHON%" tools\launch.py
pause
