"""Start the validation-selected local bird-call workbench."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import threading
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    parser.add_argument("--soundscape", action="store_true", help="Run the separate soundscape candidate")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.port is None:
        args.port = 8768 if args.soundscape else 8767
    release_file = ROOT / ("reports/soundscape_v1/candidate.json" if args.soundscape else "reports/release.json")
    if not release_file.is_file():
        raise SystemExit("正式模型尚未选定，请先完成训练与验证；本程序不会用虚构结果代替。")
    release = json.loads(release_file.read_text(encoding="utf-8"))
    model = (ROOT / release["model_path"]).resolve()
    if not model.is_file():
        raise SystemExit("已选模型文件缺失，请按项目说明同步模型。")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=2) as response:
            existing = json.load(response)
    except (OSError, ValueError):
        existing = None
    if existing is not None:
        if existing.get("ready") and existing.get("release", {}).get("model_sha256") == release["model_sha256"]:
            if not args.no_browser:
                webbrowser.open(f"http://127.0.0.1:{args.port}")
            print(f"工作台已运行：http://127.0.0.1:{args.port}")
            return
        raise SystemExit("该端口已有不同服务，请关闭它或使用 --port 指定另一端口。")
    if not args.no_browser:
        timer = threading.Timer(2.0, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}"))
        timer.daemon = True
        timer.start()
    subprocess.run([sys.executable, str(ROOT / "tools/serve.py"), "--model", str(model),
                    "--port", str(args.port)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
