"""Local WeChat preview bridge. Only the miniprogram/ tree goes to WeChat."""
from __future__ import annotations

import argparse
import errno
import hmac
import importlib
import io
import ipaddress
import json
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, quote, urlsplit

MODULES = {"identify", "annotation", "generation", "review", "china"}
PORT = 8770
MB = 1024 * 1024
APP = "tingjian-wechat-v1"
STARTED = time.monotonic()
LOCAL = {"localhost", "127.0.0.1"}
MAX_AUDIO = 100 * MB
AUDIO_REF = re.compile(r"/(?:generation/jobs/(?:[a-f0-9]{32}|web-[a-f0-9]{32}|history-[a-f0-9]{24})/(?:audio|source)\.wav|china/[a-f0-9]{32}/clip\.wav)")


def parse_path(url):
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or parts.fragment or not parts.path.startswith("/"):
        raise ValueError("请求地址无效")
    return parts.path, dict(parse_qsl(parts.query, keep_blank_values=True, max_num_fields=32))


def form_data(content_type, raw):
    # Parse the multipart envelope as bytes. Binary audio must never be decoded as text.
    header = Message()
    header["Content-Type"] = content_type
    boundary = header.get_boundary()
    if not boundary or len(boundary) > 128 or not boundary.isascii():
        raise ValueError("音频分隔符有误")
    delim = b"--" + boundary.encode("ascii")
    if not raw.startswith(delim + b"\r\n") or not raw.rstrip(b"\r\n").endswith(delim + b"--"):
        raise ValueError("上传中断，请重试")
    result, upload = {}, None
    parts = raw.split(b"\r\n" + delim, 26)
    if len(parts) > 25:
        raise ValueError("上传字段过多")
    for part in [parts[0][len(delim):], *parts[1:-1]]:
        head, sep, data = part[2:].partition(b"\r\n\r\n")
        if not sep or len(head) > 8192:
            raise ValueError("上传数据有误")
        disposition = Message()
        for line in head.split(b"\r\n"):
            key, _, val = line.partition(b":")
            if key.lower() == b"content-disposition":
                disposition["Content-Disposition"] = val.decode("utf-8", "replace").strip()
        name = disposition.get_param("name", header="Content-Disposition")
        if name == "file":
            if upload is not None or not 0 < len(data) <= MAX_AUDIO:
                raise ValueError("请选择单个100 MB以内的音频文件")
            upload = (disposition.get_filename() or "record.wav", data)
        elif name and len(name) <= 64 and len(data) <= 4096:
            result[name] = data.decode("utf-8")
        else:
            raise ValueError("上传参数有误")
    if upload is None:
        raise ValueError("请选择音频文件")
    return result, upload


def as_wav(content):
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(content)) as f:
        if f.format == "WAV" and f.subtype == "PCM_16":
            return content
        if f.channels not in (1, 2) or f.frames * f.channels > 64 * MB:
            raise ValueError("音频过大，请截短后播放")
        out = io.BytesIO()
        with sf.SoundFile(out, mode="w", samplerate=f.samplerate, channels=f.channels,
                          format="WAV", subtype="PCM_16") as w:
            for block in f.blocks(blocksize=65536, dtype="float32"):
                w.write(block)
        return out.getvalue()


def dispatch(method, path, query, body, upload):
    if path == "/health" and method == "GET":
        return {"app": APP, "ready": True, "uptime": int(time.monotonic() - STARTED)}
    name = path.split("/", 2)[1] if "/" in path else ""
    if name not in MODULES:
        return None
    if method == "POST" and path == "/identify" and "source" in body:
        source, params = parse_path(str(body["source"]))
        if upload or body.get("example") or not AUDIO_REF.fullmatch(source):
            raise ValueError("请选择一个可回送的音频片段")
        clip = dispatch("GET", source, params, {}, None)
        if not isinstance(clip, tuple) or not clip[0].startswith("audio/"):
            raise ValueError("请重新选择音频")
        upload = (clip[2], clip[1])
    module = importlib.import_module("backend." + name)
    result = module.handle(method, path, query, body, upload)
    if query.get("play") == "1" and isinstance(result, tuple) and result[0].startswith("audio/"):
        return "audio/wav", as_wav(result[1]), "preview.wav"
    return result


class Bridge(ThreadingHTTPServer):
    request_queue_size = 20
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, host="127.0.0.1", port=PORT, code=None):
        self.code = code
        self.last_pair = None
        self.capacity = threading.BoundedSemaphore(6)
        super().__init__((host, port), Handler)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(90)

    def log_message(self, *args):
        pass

    def reply(self, code, value):
        filename = None
        if isinstance(value, tuple):
            mime, raw, filename = value
        else:
            mime = "application/json; charset=utf-8"
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(filename, safe=""))
        self.end_headers()
        self.wfile.write(raw)

    def valid_origin_address(self):
        host = self.headers.get("Host", "").lower()
        bind = self.server.server_address[0]
        hosts = LOCAL if bind in LOCAL else {bind}
        if host not in {f"{item}:{self.server.server_port}" for item in hosts}:
            return False
        if self.server.code is None:
            return self.client_address[0] == "127.0.0.1"
        return private_address(ipaddress.ip_address(self.client_address[0]))

    def authorized(self):
        if not self.valid_origin_address() or self.headers.get("X-Tingjian-Client") != APP:
            return False
        return self.server.code is None or hmac.compare_digest(
            self.headers.get("X-Tingjian-Pair", "").encode(), self.server.code.encode())

    def process(self):
        # A static, read-only reachability check for the phone's browser.
        # No session information, model status or task data is exposed here.
        if self.path == "/" and self.command == "GET" and self.valid_origin_address():
            return self.reply(200, ("text/plain; charset=utf-8",
                "听见服务已连通。请回到微信小程序，在手机预览中输入电脑窗口显示的连接码。".encode(), None))
        if not self.authorized():
            return self.reply(403, {"error": "连接码或地址已变更，请在识别页重新连接电脑"})
        path, query = parse_path(self.path)
        if not path.startswith("/api/"):
            return self.reply(404, {"error": "找不到接口"})
        path = path[4:]
        if self.command == "GET" and path == "/health" and self.server.code is not None:
            self.server.last_pair = time.strftime("%H:%M:%S")
        body, upload = {}, None
        if self.command == "POST":
            length = int(self.headers.get("Content-Length", "-1"))
            content_type = self.headers.get("Content-Type", "")
            mime = content_type.partition(";")[0].lower()
            limit = MB
            if mime == "multipart/form-data" and path in ("/annotation", "/identify"):
                limit += MAX_AUDIO if path == "/annotation" else 30 * MB
            if not 0 <= length <= limit or self.headers.get("Transfer-Encoding"):
                return self.reply(413, {"error": "上传大小超出限制，识别上限30 MB，分段标注上限100 MB"})
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("上传中断，请重新选择录音")
            if mime == "application/json":
                body = json.loads(raw) if length else {}
                if not isinstance(body, dict):
                    raise ValueError("请检查输入参数")
            elif mime == "multipart/form-data" and path in ("/annotation", "/identify"):
                body, upload = form_data(content_type, raw)
            else:
                return self.reply(415, {"error": "请使用 JSON 或表单上传"})
        result = dispatch(self.command, path, query, body, upload)
        if result is None:
            return self.reply(404, {"error": "服务中找不到这条记录"})
        return self.reply(200, result)

    def do_GET(self):
        if not self.server.capacity.acquire(blocking=False):
            return self.reply(503, {"error": "本机正在处理其他请求，请稍后重试"})
        try:
            self.process()
        except (ConnectionError, TimeoutError):
            pass
        except (FileNotFoundError, KeyError, IndexError):
            self.reply(404, {"error": "请确认数据盘已连接，并刷新录音或任务列表"})
        except (ValueError, RuntimeError, TypeError) as exc:
            msg = str(exc)
            if re.search(r"[A-Za-z]:[\\/]|Traceback", msg):
                traceback.print_exc()
                msg = "本机音频或模型文件异常，请查看服务窗口"
            self.reply(400, {"error": msg[:350] or "请检查输入内容"})
        except Exception:
            traceback.print_exc()
            self.reply(500, {"error": "处理失败，请在电脑的服务窗口查看具体原因"})
        finally:
            self.server.capacity.release()

    do_POST = do_GET


def private_address(ip):
    return any(ip in ipaddress.ip_network(net) for net in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12"))


def lan_ip(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ValueError:
        raise argparse.ArgumentTypeError("请填写电脑的私网 IPv4 地址") from None
    if not private_address(address):
        raise argparse.ArgumentTypeError("请填写电脑的私网 IPv4 地址")
    return str(address)


def windows_lan_interfaces():
    # Query local adapter metadata only. No network traffic or administrator access.
    script = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
foreach ($nic in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
    if ($nic.OperationalStatus -ne 'Up') { continue }
    $props = $nic.GetIPProperties()
    foreach ($gateway in $props.GatewayAddresses) {
        if ($gateway.Address.AddressFamily -ne 'InterNetwork') { continue }
        foreach ($ip in $props.UnicastAddresses) {
            if ($ip.Address.AddressFamily -ne 'InterNetwork') { continue }
            [PSCustomObject]@{
                type = $nic.NetworkInterfaceType.ToString()
                name = $nic.Name + ' ' + $nic.Description
                ip = $ip.Address.IPAddressToString
                mask = $ip.IPv4Mask.IPAddressToString
                gateway = $gateway.Address.IPAddressToString
            } | ConvertTo-Json -Compress
        }
    }
}
"""
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, encoding="utf-8-sig", timeout=8, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def select_lan_ip():
    if sys.platform != "win32":
        # Hostname resolution alone cannot distinguish a Wi-Fi interface from a VM.
        try:
            ips = {ip for ip in socket.gethostbyname_ex(socket.gethostname())[2]
                   if private_address(ipaddress.IPv4Address(ip))}
        except (OSError, ValueError):
            return None
        return next(iter(ips)) if len(ips) == 1 else None
    try:
        interfaces = windows_lan_interfaces()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    priority = {"Wireless80211": 0, "Ethernet": 1, "GigabitEthernet": 1}
    eligible = []
    for nic in interfaces:
        if nic["type"] not in priority or re.search(
                r"VMware|VMnet|vEthernet|Virtual|WSL|Hyper-V|VPN|TAP-Windows|WireGuard|Tailscale|ZeroTier",
                nic["name"], re.I):
            continue
        try:
            ip = ipaddress.IPv4Interface(f"{nic['ip']}/{nic['mask']}")
            gateway = ipaddress.IPv4Address(nic["gateway"])
        except ValueError:
            continue
        if (private_address(ip.ip) and not gateway.is_unspecified and gateway in ip.network
                and gateway != ip.ip):
            eligible.append((priority[nic["type"]], ip.ip))
    return str(min(eligible)[1]) if eligible else None


def pairing_panel(local, phone):
    """Show the ephemeral code on the PC, and give the user an explicit stop button."""
    import tkinter as tk
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("连接面板无法显示。") from exc
    window.title("听见 · 手机连接")
    window.resizable(False, False)
    window.configure(bg="#f6f6ef", padx=26, pady=20)
    def line(text, size=11, color="#466058", bold=False):
        label = tk.Label(window, text=text, font=("Microsoft YaHei", size, "bold" if bold else "normal"),
                         fg=color, bg="#f6f6ef", justify="left", anchor="w")
        label.pack(fill="x", pady=3)
        return label
    line("听见   /   手机连接", 16, "#154f43", True)
    status = line("服务已启动，等待手机配对", 11, "#146958")
    line("手机和电脑连接同一 Wi-Fi，在小程序中选择手机预览。")
    line("电脑地址", 10)
    line(f"{phone.server_address[0]}:{phone.server_port}", 19, "#174d40", True)
    line("本次连接码", 10)
    line(phone.code, 22, "#174d40", True)
    line("若遇到域名校验，在手机小程序右上角菜单中打开调试。", 10)
    line("关闭此窗口将停止服务，本次连接码随即失效。", 10)
    tk.Button(window, text="停止服务", command=window.destroy, relief="flat", pady=6,
              font=("Microsoft YaHei", 11), bg="#146958", fg="white").pack(fill="x", pady=(12,0))
    def refresh():
        if phone.last_pair:
            status.configure(text="上次手机配对成功   " + phone.last_pair)
        window.after(1000, refresh)
    refresh()
    threading.Thread(target=local.serve_forever, daemon=True).start()
    try:
        window.mainloop()
    finally:
        local.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--lan", action="store_true", help="另在本机的私网地址监听并显示临时连接码")
    parser.add_argument("--lan-ip", type=lan_ip, help="指定电脑连接手机所用的私网 IPv4 地址，同时启用手机预览")
    parser.add_argument("--panel", action="store_true", help="在电脑窗口显示连接码和停止按钮")
    args = parser.parse_args()
    try:
        local = Bridge(port=args.port)
    except OSError as exc:
        # Leave a running simulator or another service on the default port intact.
        if not (args.panel and args.lan and args.port == PORT and
                exc.errno in (errno.EADDRINUSE, 10048)):
            raise
        local = Bridge(port=0)
        print(f"默认端口已占用。本次手机预览请使用窗口显示的端口 {local.server_port}。", flush=True)
    print(f"听见 · 开发者工具 http://127.0.0.1:{local.server_port}", flush=True)
    extra = []
    if args.lan or args.lan_ip:
        code = f"{secrets.randbelow(10**10):010d}"
        addr = args.lan_ip or select_lan_ip()
        if addr:
            try:
                server = Bridge(addr, local.server_port, code)
            except OSError as exc:
                print(f"手机预览服务启动失败，地址 {addr}，原因 {exc}", flush=True)
            else:
                extra.append(server)
                threading.Thread(target=server.serve_forever, daemon=True).start()
                print(f"手机连接地址 http://{addr}:{local.server_port}     本次连接码 {code}", flush=True)
        else:
            print("请连接有网关的局域网后重启，或运行 server.py --lan-ip 指定电脑的私网地址。", flush=True)
    if extra:
        print("手机和电脑请连接同一 Wi-Fi。手机浏览器可打开上面的地址测试网络。", flush=True)
        print("如微信提示域名校验，请点小程序右上角「···」→「开发调试」→「打开调试」，再进入手机预览。", flush=True)
    print("保持此窗口开启。按 Ctrl+C 停止服务。", flush=True)
    try:
        if extra and args.panel:
            try:
                pairing_panel(local, extra[0])
            except (ImportError, RuntimeError) as exc:
                print(f"请使用终端中的连接码。{exc}", flush=True)
                local.serve_forever()
        else:
            local.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for remote in extra:
            remote.shutdown()
            remote.server_close()
        local.server_close()


if __name__ == "__main__":
    main()
