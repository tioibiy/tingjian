"""Freeze native-duration checks without splicing or repeating audio."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from animal_voice.benchmark import make_benchmark
from animal_voice.common import write_json
from animal_voice.planning import make_plan


def main():
    config = json.loads((ROOT / 'configs/stable_audio_3_base_local.json').read_text())
    config['max_duration_seconds'] = 120
    write_json(ROOT / 'configs/stable_audio_3_long_v2.json', config)
    cat = next(x for x in make_benchmark() if x['job_id'] == 'cat-spaced-s29')
    dog = next(x for x in make_benchmark() if x['job_id'] == 'dog-repeated-s17')
    bird = {**cat, 'label': 'generic_bird', 'animal_group': 'bird', 'seed': 101,
            'prompt': 'Several bouts of songbirds chirping, separated by clearly audible pauses. Close recording, no speech or music.'}
    jobs = []
    for source in (cat, bird):
        for duration in (30, 60, 120):
            jobs.append({**source, 'benchmark_version': 'animal-voice-native-duration-v2',
                         'job_id': f"{source['label']}-spaced-{duration}s-s{source['seed']}",
                         'duration_seconds': duration})
    jobs.append({**dog, 'benchmark_version': 'animal-voice-native-duration-v2',
                 'job_id': 'dog-repeated-120s-s17', 'duration_seconds': 120})
    destination = ROOT / 'benchmarks/long_v2.jsonl'
    destination.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in jobs), encoding='utf8')
    write_json(ROOT / 'reports/plan_native_long_v2.json', make_plan(jobs, config))
    print(f'Frozen {len(jobs)} native-duration jobs; not generated yet.')


if __name__ == '__main__':
    main()
