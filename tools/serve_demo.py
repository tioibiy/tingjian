"""Run the loopback demo; connect a trusted long-lived executor explicitly.

Example (after the executor adapter exists):
    python tools/serve_demo.py --executor-factory animal_voice.demo_executor:create_executor

The factory receives ``config=<validated model config dict>`` and returns the
executor described by animal_voice.web. Keep factory initialization cheap and
load the model lazily inside the executor so the page can show loading status.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_voice.planning import max_generation_duration, validate_config
from animal_voice.web import AnnotationService, JobService, make_http_server


def main(argv=None):
    parser = argparse.ArgumentParser(description="动物声音生成本地演示；远程请使用 SSH 端口转发")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "runs" / "web")
    parser.add_argument("--history-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "stable_audio_3_long_v2.json")
    parser.add_argument("--executor-factory", default="animal_voice.demo_executor:create_executor", help="受信任的 module:factory；默认使用真实模型执行器，不生成模拟结果")
    parser.add_argument("--read-only", action="store_true", help="浏览并试听已生成的结果；适用于没有模型环境的本机")
    parser.add_argument("--annotation-dir", type=Path, default=ROOT / "runs" / "annotations", help="上传音频与可编辑标签的本地保存目录")
    parser.add_argument("--annotation-config", type=Path, default=ROOT / "configs" / "annotation_panns_calibrated_v1.json", help="受信任的本地音频标注模型配置；默认采用经验证划分选择的阈值")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    executor = None
    if not args.read_only:
        module_name, separator, factory_name = args.executor_factory.partition(":")
        if not separator or not module_name or not factory_name or "." in factory_name:
            parser.error("--executor-factory 必须为 module:factory")
        factory = getattr(importlib.import_module(module_name), factory_name)
        executor = factory(config=config)
        if not callable(executor):
            parser.error("执行器工厂必须返回可调用对象")
    from animal_voice import annotation
    def annotate(source, output, *, progress, cancel_event):
        return annotation.analyze_audio(source, output, config_path=args.annotation_config, progress=progress, cancel_event=cancel_event)
    capabilities = annotation.get_capabilities(config_path=args.annotation_config) if hasattr(annotation, "get_capabilities") else {"formats": ["wav"]}
    annotations = AnnotationService(args.annotation_dir, processor=annotate, capabilities=capabilities,
                                    max_bytes=capabilities.get("max_bytes", 100 * 1024 * 1024),
                                    max_duration_seconds=capabilities.get("max_duration_seconds", 300))
    service = None
    try:
        service = JobService(args.data_dir, executor=executor, history_dir=args.history_dir,
                             model_info={key: config.get(key) for key in ("backend", "model_id", "revision", "experiment_name", "num_inference_steps", "guidance_scale")},
                             max_duration_seconds=max_generation_duration(config))
        server = make_http_server(service, host=args.host, port=args.port, web_root=ROOT / "web", annotation_service=annotations)
        print(f"Animal Voice Lab: http://{args.host}:{server.server_port}", flush=True)
        print("生成服务已连接；任务按顺序运行。" if executor else "当前可浏览并试听已生成的结果，启动生成服务后可创建声音。", flush=True)
        try:
            server.serve_forever(poll_interval=.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        if service:
            service.close()
        annotations.close()


if __name__ == "__main__":
    main()
