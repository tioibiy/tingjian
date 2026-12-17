"""Fixed development comparison; preserve every seed and never tune on confirmation."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    baseline = json.loads((ROOT / 'configs/sa3_raw_diagnostic_v2.json').read_text(encoding='utf-8'))
    variants = [('base', 7.0, 50), ('cfg3', 3.0, 50), ('cfg3_steps100', 3.0, 100)]
    for name, cfg, steps in variants:
        config = dict(baseline, guidance_scale=cfg, num_inference_steps=steps)
        config_path = ROOT / f'configs/sa3_small_{name}_sweep_v2.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        output = ROOT / f'runs/sa3_small_{name}_dev_v2'
        if output.exists():
            raise FileExistsError(output)
        command = [sys.executable, str(ROOT / 'tools/generation_v2_raw_capture.py'),
                   '--config', str(config_path), '--plan', str(ROOT / 'reports/generation_v2_cat_development_plan.json'),
                   '--output', str(output)]
        with (ROOT / f'reports/sa3_small_{name}_dev_v2.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(json.dumps({'variant': name, 'exit_code': result.returncode}), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
