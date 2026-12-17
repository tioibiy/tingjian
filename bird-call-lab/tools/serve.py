"""Local bird-call recognition workbench. Audio remains on the serving machine."""
from __future__ import annotations
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MAX_BYTES = 30 * 1024 * 1024
ALLOWED = {".wav", ".flac", ".mp3", ".ogg"}
EXAMPLE = ROOT / "data/ceb/crops/CEB-XC817770-ann14572.flac"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--beats-source", type=Path)
    args = parser.parse_args()
    engine, lock = None, threading.Lock()
    preview = bool(args.model and args.model.resolve() == (ROOT / "runs/ceb_soundscape_species_v1/model.joblib").resolve())
    release_path = ROOT / ("reports/soundscape_v1/candidate.json" if preview else "reports/release.json")
    report_path = ROOT / ("reports/soundscape_v1/index.html" if preview else "reports/final_report.html")
    release = json.loads(release_path.read_text(encoding="utf-8")) if release_path.exists() else {}
    if preview:
        with args.model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != release.get("model_sha256"):
            raise ValueError("Soundscape model differs from the selected candidate")
    elif args.model and release and (ROOT / release["model_path"]).resolve() != args.model.resolve():
        release = {"stage": "custom", "note": "自选模型，训练覆盖和历史成绩以该模型的记录为准。"}
        report_path = None
    if args.model:
        from birdcall.inference import Predictor
        engine = Predictor(args.model.resolve(), device=args.device,
                           beats_checkpoint=args.beats_checkpoint, beats_source=args.beats_source)
    names_path = ROOT / "web/species_names.json"
    species_names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else {}
    coverage_path = ROOT / "web/training_coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.exists() else {}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data, mime="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send(200, (ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.send(200, {"ready": engine is not None, "model_name": args.model.parent.name if args.model else None,
                                "device": args.device, "release": release,
                                "species_names": species_names,
                                "training_coverage": coverage,
                                "species": engine.artifact["model"].species_classes if engine else [],
                                "types": engine.artifact["model"].type_classes if engine else [],
                                "max_bytes": MAX_BYTES})
            elif self.path == "/report" and report_path and report_path.exists():
                self.send(200, report_path.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/example" and EXAMPLE.exists():
                self.send(200, EXAMPLE.read_bytes(), "audio/flac")
            else:
                self.send(404, {"error": "未找到该页面"})

        def do_POST(self):
            if self.path != "/api/predict":
                return self.send(404, {"error": "未找到该操作"})
            origin = self.headers.get("Origin", "")
            if origin and origin not in {f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"}:
                return self.send(403, {"error": "请在本机工作台上传音频"})
            if engine is None:
                return self.send(503, {"error": "尚未加载训练模型，请用 --model 启动工作台"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send(400, {"error": "音频大小无效"})
            suffix = Path(self.headers.get("X-Filename", "audio.wav")).suffix.lower()
            if size <= 0 or size > MAX_BYTES or suffix not in ALLOWED:
                return self.send(400, {"error": "请选择 30 MB 以内的 WAV、FLAC、MP3 或 OGG 音频"})
            if not lock.acquire(blocking=False):
                return self.send(409, {"error": "正在分析上一条音频，请稍后重试"})
            try:
                self.connection.settimeout(60)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    return self.send(400, {"error": "音频上传未完成"})
                task = ROOT / "runs/uploads" / uuid.uuid4().hex
                task.mkdir(parents=True)
                audio = task / ("input" + suffix)
                audio.write_bytes(raw)
                import soundfile as sf
                info = sf.info(audio)
                if info.duration < .05 or info.duration > 30 or info.channels > 2 or info.samplerate > 192000:
                    return self.send(400, {"error": "请截取 0.05–30 秒、单声道或双声道的鸣叫片段；建议不超过 5 秒"})
                result = engine.predict(audio, top_k=5)
                result["model_name"] = args.model.parent.name
                result["model_sha256"] = release.get("model_sha256")
                result["task_id"] = task.name
                (task / "prediction.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                self.send(200, result)
            except (ValueError, RuntimeError, OSError) as exc:
                self.send(400, {"error": "无法分析此音频：" + str(exc)[:240]})
            finally:
                lock.release()

        def log_message(self, fmt, *values):
            print(fmt % values, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Bird Call Lab: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
