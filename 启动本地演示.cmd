@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ANIMAL_VOICE_PYTHON=%~dp0.venv-analysis\Scripts\python.exe"
if not exist "%ANIMAL_VOICE_PYTHON%" set "ANIMAL_VOICE_PYTHON=python"
echo 请在浏览器打开 http://127.0.0.1:8766
echo 本地可上传混合音频、自动分段标注，并试听和下载已保存的声音。
echo 如果分析环境或模型未就绪，页面会明确提供手动标注模式。
echo 创建新声音需要已分配GPU的生成服务；本机入口不加载生成模型。
echo 关闭此窗口或按 Ctrl+C 可停止本地服务。
"%ANIMAL_VOICE_PYTHON%" tools\serve_demo.py --read-only --port 8766 --config configs\stable_audio_3_long_v2.json
pause
