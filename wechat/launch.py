"""Local-only project launcher. Limit the IDE root to the native preview."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import server

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
CONFIG = PROJECT / "project.config.json"


def read_appid():
    return json.loads(CONFIG.read_text(encoding="utf-8-sig")).get("appid", "")


def find_cli():
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        folder = os.environ.get(var)
        if folder:
            for folder_name in ("微信web开发者工具", "微信开发者工具"):
                path = Path(folder) / "Tencent" / folder_name / "cli.bat"
                if path.is_file():
                    return path
    return None


def open_project(phone):
    cli = find_cli()
    real = re.fullmatch(r"wx[0-9a-fA-F]{16}", read_appid())
    if not real:
        print("首次使用时，在微信开发者工具中导入下方目录，在 AppID 一栏选择当前微信的测试号。")
    print(f"小程序工程  {PROJECT}", flush=True)
    if cli is None:
        print("请在开发者工具里手动导入上面的目录。")
        return
    try:
        args = [str(cli), "open", "--lang", "zh", "--project", str(PROJECT)]
        result = subprocess.run(args, cwd=PROJECT, timeout=65, check=False)
        if result.returncode:
            print("请在开发者工具里点击「导入」，选择上面的工程目录。")
            return
        if phone and real:
            print("正在请求仅供本次使用的微信预览码…", flush=True)
            args[1] = "preview"
            code = subprocess.run(args, cwd=PROJECT, timeout=120, check=False)
            if code.returncode == 0:
                return
        if phone:
            print("请在工具中选好 AppID 后点「预览」，用开发者微信扫码。")
    except (OSError, subprocess.SubprocessError):
        print("请在开发者工具里手动导入上面的目录。")


def running():
    conn = http.client.HTTPConnection("127.0.0.1", server.PORT, timeout=2)
    try:
        conn.request("GET", "/api/health", headers={"X-Tingjian-Client": server.APP})
        r = conn.getresponse()
        return r.status == 200 and json.loads(r.read()).get("app") == server.APP
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phone", action="store_true")
    mode.add_argument("--offline", action="store_true", help="preview on a phone without a PC inference service")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.check:
        print(f"开发工具 {find_cli()}\n工程 {PROJECT}\nAppID 状态 " +
              ("已设置" if re.fullmatch(r"wx[0-9a-fA-F]{16}", read_appid()) else "待选择测试号或开发者 AppID"))
        return
    if args.offline:
        print("正在打开微信预览。扫码后可直接使用本机识别和宠物互动。")
        open_project(phone=True)
        return
    if not args.phone and running():
        open_project(False)
        return
    threading.Thread(target=open_project, args=(args.phone,), daemon=True, name="wechat-ide").start()
    sys.argv = [str(PROJECT / "server.py")] + (["--lan", "--panel"] if args.phone else [])
    try:
        server.main()
    except OSError as exc:
        print(f"服务启动失败，请检查端口 {server.PORT}。{exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
