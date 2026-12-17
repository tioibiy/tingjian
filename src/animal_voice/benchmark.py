import math
import re

VERSION = "animal-voice-benchmark-v1"
SEEDS = (17, 29, 43, 71)
# These are sound task labels, not claims of species-level taxonomy.
LABELS = (
    ("dog", "mammal", "dog barking"),
    ("cat", "mammal", "cat meowing"),
    ("cow", "mammal", "cow mooing"),
    ("sheep", "mammal", "sheep bleating"),
    ("pig", "mammal", "pig grunting"),
    ("horse", "mammal", "horse neighing"),
    ("crow", "bird", "crow cawing"),
    ("rooster", "bird", "rooster crowing"),
    ("duck", "bird", "duck quacking"),
    ("frog", "amphibian", "frog croaking"),
    ("cricket", "insect", "cricket chirping"),
    ("cicada", "insect", "cicada buzzing"),
)
SCENARIOS = (
    ("single", "One short isolated bout of {sound}, followed by silence. Close recording, no speech or music."),
    ("repeated", "Several bouts of {sound} repeated in quick succession. Close recording, no speech or music."),
    ("spaced", "Several bouts of {sound}, separated by clearly audible pauses. Close recording, no speech or music."),
    ("fading", "Repeated {sound}, starting loud and gradually becoming quieter. No speech or music."),
)


def make_benchmark():
    return [
        {
            "benchmark_version": VERSION,
            "job_id": f"{label}-{scenario}-s{seed}",
            "label": label,
            "animal_group": group,
            "scenario": scenario,
            "prompt": template.format(sound=sound),
            "duration_seconds": 5.0,
            "seed": seed,
        }
        for label, group, sound in LABELS
        for scenario, template in SCENARIOS
        for seed in SEEDS
    ]


def validate_jobs(jobs):
    if not jobs:
        raise ValueError("任务清单为空")
    seen = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("每个任务必须是对象")
        for field in ("benchmark_version", "job_id", "label", "animal_group", "scenario", "prompt"):
            if not isinstance(job.get(field), str) or not job[field].strip():
                raise ValueError(f"任务缺少非空字段 {field}")
        identity = job["job_id"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,119}", identity):
            raise ValueError(f"不安全的 job_id: {identity}")
        if identity in seen:
            raise ValueError(f"重复 job_id: {identity}")
        seen.add(identity)
        duration = job.get("duration_seconds")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 1 <= duration <= 120:
            raise ValueError(f"{identity}: duration_seconds 应在 1 到 120 秒之间；实际限制还取决于模型配置")
        seed = job.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError(f"{identity}: seed 应为 32 位非负整数")
