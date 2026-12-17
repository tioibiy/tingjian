"""Freeze a separate generic-bird supplement without changing the 12-class benchmark."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from animal_voice.benchmark import SCENARIOS, SEEDS
from animal_voice.common import object_hash, write_json
from animal_voice.planning import make_plan


def main():
    jobs = [
        {
            "benchmark_version": "animal-voice-generic-bird-supplement-v1",
            "job_id": f"generic_bird-{scenario}-s{seed}",
            "label": "generic_bird", "animal_group": "bird", "scenario": scenario,
            "prompt": template.format(sound="bird chirping"),
            "duration_seconds": 5.0, "seed": seed,
        }
        for scenario, template in SCENARIOS for seed in SEEDS
    ]
    plans = {}
    for model, config_name in (("base", "stable_audio_3_base_local.json"), ("lora", "stable_audio_3_lora_pilot.json")):
        config = json.loads((ROOT / "configs" / config_name).read_text(encoding="utf-8-sig"))
        plans[model] = make_plan(jobs, config)
    adapter_fields = {"adapter_path", "adapter_sha256", "adapter_strength"}
    if plans["base"]["config"] != {key: value for key, value in plans["lora"]["config"].items() if key not in adapter_fields}:
        raise ValueError("Base and LoRA generation parameters differ beyond the adapter")
    paths = {model: ROOT / "reports" / f"plan_sa3_generic_bird_{model}_v1.json" for model in plans}
    if any(path.exists() for path in paths.values()):
        raise ValueError("Supplement plan already exists; do not overwrite the frozen prompts")
    for model, plan in plans.items():
        write_json(paths[model], plan)
    print(json.dumps({"status": "planned_not_generated", "jobs_per_model": len(jobs), "benchmark_sha256": object_hash(jobs), "plans": {model: str(path) for model, path in paths.items()}, "scope": "Separate coverage supplement for the fifth training label; excluded from the original 12-class benchmark macro."}, indent=2))


if __name__ == "__main__":
    main()
