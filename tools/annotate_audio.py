"""Analyze a local audio file; never contacts remote services or uses a GPU."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.annotation import analyze_audio


def main():
    parser = argparse.ArgumentParser(description="本地多标签声事件分段标注")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--require-model", action="store_true")
    args = parser.parse_args()
    result = analyze_audio(args.audio, args.output_dir, config_path=args.config, allow_manual_only=not args.require_model,
                           progress=lambda value, message: print(json.dumps({"progress": round(value, 3), "message": message}, ensure_ascii=False), flush=True))
    print(json.dumps({"mode": result["annotation_mode"], "events": len(result["events"]), "duration_seconds": result["duration_seconds"], "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
