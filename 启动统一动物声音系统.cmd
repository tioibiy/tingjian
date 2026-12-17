@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ANIMAL_STUDIO_PYTHON=%~dp0.venv-analysis\Scripts\python.exe"
if not exist "%ANIMAL_STUDIO_PYTHON%" (
  echo 未找到本机识别环境，请查看 docs\源码范围.md。
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
echo 动物声音统一工作台：http://127.0.0.1:8768
echo 保持本窗口开启；按 Ctrl+C 停止服务。
"%ANIMAL_STUDIO_PYTHON%" animal-sound-studio\server.py
pause
