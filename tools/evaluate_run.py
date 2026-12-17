"""Read-only technical evaluation, optional CLAP, and blinded listening sheets.

Examples (from the project root; no playback occurs):
  python tools/evaluate_run.py metrics --run runs/demo/run.json --output reports/demo_eval
  python tools/evaluate_run.py metrics --run runs/demo/run.json --output reports/demo_clap --clap-model models/clap-htsat-unfused
  python tools/evaluate_run.py blind-template --run runs/demo/run.json --output reports/listening_v1
  python tools/evaluate_run.py blind-summary --key reports/listening_v1/organizer_key.json --ratings completed_rater1.csv --output reports/listening_summary.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from animal_voice.common import write_json
from animal_voice.evaluation import ClapScorer, MetricConfig, create_listening_pack, evaluate_run, summarize_listening


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立音频检查与盲听；代理指标不等于听感真值，不修改或播放原始音频")
    commands = parser.add_subparsers(dest="command", required=True)
    metrics = commands.add_parser("metrics", help="读取真实 run.json；输出 evaluation.json 和 metrics.csv")
    metrics.add_argument("--run", required=True)
    metrics.add_argument("--output", required=True)
    metrics.add_argument("--window-ms", type=float, default=20)
    metrics.add_argument("--silence-dbfs", type=float, default=-50)
    clap_selection = metrics.add_mutually_exclusive_group()
    clap_selection.add_argument("--clap-model", help="可选：本地CLAP目录，或官方ID laion/clap-htsat-unfused（默认仅缓存）")
    clap_selection.add_argument("--clap-config", help="可选：固定修订及权重哈希配置，例如configs/clap_evaluator.json")
    metrics.add_argument("--clap-revision", default="main")
    metrics.add_argument("--clap-threads", type=int, default=4)
    metrics.add_argument("--allow-model-download", action="store_true", help="显式允许可选CLAP模型下载；默认不联网")
    blind = commands.add_parser("blind-template", help="复制原始音频为匿名文件并产生空白评分表")
    blind.add_argument("--run", action="append", required=True, help="可重复指定以混合比较多个run")
    blind.add_argument("--output", required=True)
    blind.add_argument("--seed", type=int, default=20261016)
    summary = commands.add_parser("blind-summary", help="汇总人工填写的评分表；空白不当作0分")
    summary.add_argument("--key", required=True)
    summary.add_argument("--ratings", action="append", required=True)
    summary.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "metrics":
            scorer = None
            if args.clap_config:
                config = json.loads(Path(args.clap_config).read_text(encoding="utf-8-sig"))
                if config.get("schema_version") != "animal-voice-clap-config-v1":
                    raise ValueError("Unsupported CLAP evaluator config")
                source = Path(config["local_model_dir"])
                if not source.is_absolute():
                    source = Path(__file__).resolve().parents[1] / source
                source = str(source)
                if not Path(source).is_dir() and args.allow_model_download:
                    source = config["model_id"]
                scorer = ClapScorer(source, revision=config["revision"], allow_download=args.allow_model_download, cpu_threads=config.get("cpu_threads", args.clap_threads), expected_model_sha256=config["expected_weight_sha256"])
            elif args.clap_model:
                scorer = ClapScorer(args.clap_model, revision=args.clap_revision, allow_download=args.allow_model_download, cpu_threads=args.clap_threads)
            result = evaluate_run(args.run, args.output, config=MetricConfig(window_ms=args.window_ms, silence_dbfs=args.silence_dbfs), semantic_scorer=scorer)
            print(json.dumps({key: result[key] for key in ("status", "completed_audio_count", "analyzed_count", "invalid_or_failed_count", "semantic_scored_count", "semantic_failed_or_skipped_count")}, ensure_ascii=False, indent=2))
            return 0 if result["status"] == "completed" else 2
        if args.command == "blind-template":
            result = create_listening_pack(args.run, args.output, randomization_seed=args.seed)
        else:
            result = summarize_listening(args.ratings, args.key)
            if Path(args.output).exists():
                raise ValueError("Output already exists; choose a new summary path")
            write_json(args.output, result)
            result = {key: result[key] for key in ("status", "raters", "scored_rows", "complete_rows", "partial_rows", "unscored_rows")}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
