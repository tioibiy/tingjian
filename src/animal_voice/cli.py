import argparse
import json
from pathlib import Path
import sys

from .benchmark import make_benchmark
from .common import canonical_bytes, read_jsonl, write_json
from .data import validate_manifest
from .doctor import environment_report
from .planning import make_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description="多动物声音生成实验：准备、检查与真实模型运行")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="只读环境检查，不加载模型")
    doctor.add_argument("--output")
    benchmark = commands.add_parser("benchmark", help="写固定 192 条提示词任务，不生成音频")
    benchmark.add_argument("--output", required=True)
    plan = commands.add_parser("plan", help="生成可审查的模型任务清单")
    plan.add_argument("--benchmark", required=True)
    plan.add_argument("--config", required=True)
    plan.add_argument("--output", required=True)
    data = commands.add_parser("validate-data", help="检查来源字段、录音组/哈希泄漏及文件路径")
    data.add_argument("--manifest", required=True)
    data.add_argument("--data-root", required=True)
    data.add_argument("--metadata-only", action="store_true")
    data.add_argument("--output")
    run = commands.add_parser("run", help="真实模型推理；默认单卡、单条、离线缓存")
    run.add_argument("--plan", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--limit", type=int, default=1)
    run.add_argument("--gpu", help="建议省略以继承分配的第一张卡；已有 CUDA_VISIBLE_DEVICES 时只接受列表中的原样设备标识")
    run.add_argument("--allow-download", action="store_true", help="允许下载模型及相关组件；默认只读已缓存权重")
    args = parser.parse_args(argv)
    try:
        if args.command == "benchmark":
            rows = make_benchmark()
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"\n".join(canonical_bytes(row) for row in rows) + b"\n")
            result = {"status": "benchmark_written_not_generated", "jobs": len(rows), "output": str(target)}
        elif args.command == "plan":
            config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
            result = make_plan(read_jsonl(args.benchmark), config)
            write_json(args.output, result)
            result = {key: value for key, value in result.items() if key not in {"jobs", "config"}}
        elif args.command == "doctor":
            result = environment_report()
            if args.output:
                write_json(args.output, result)
        elif args.command == "validate-data":
            result = validate_manifest(read_jsonl(args.manifest), args.data_root, check_files=not args.metadata_only)
            if args.output:
                write_json(args.output, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["valid"] else 2
        else:
            from .runner import run_plan
            result = run_plan(json.loads(Path(args.plan).read_text(encoding="utf-8-sig")), args.output_dir, args.limit, args.gpu, args.allow_download)
            result = {"status": result["status"], "completed_jobs": len(result["completed_jobs"]), "output_dir": args.output_dir}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"错误：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
