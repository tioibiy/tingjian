"""Publish a traceable preview copy of a completed diagnostic to the workbench."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from animal_voice.common import file_hash, object_hash, write_json
from animal_voice.planning import make_plan
from generation_v2_validation import load_diagnostic, read_verified_audio


def export(source, output, name):
    import numpy as np
    import soundfile as sf
    source, report, rows = load_diagnostic(source)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    config = dict(report['config'], experiment_name=name)
    config.setdefault('max_duration_seconds', 30)
    config.setdefault('model_id', config.get('model_repo'))
    config.setdefault('negative_prompt', '')
    jobs = report['plan']['jobs']
    if any(set(job) & {'num_inference_steps', 'guidance_scale', 'chunked_decode'} for job in jobs):
        raise ValueError('Standard preview exports cannot reproduce per-job generation overrides; use separate configurations')
    plan = make_plan(jobs, config)
    # Validate every source before creating any publishable output directory.
    for row in rows:
        read_verified_audio(source, row)
    result = {'schema_version': 'animal-voice-run-v1', 'status': 'starting',
              'started_at_utc': report['started_at_utc'], 'plan': plan, 'plan_sha256': object_hash(plan),
              'source_diagnostic': {'path': str(source), 'sha256': file_hash(source),
                                    'schema_version': report['schema_version'], 'plan_sha256': report['plan_sha256']},
              'model': report.get('model'), 'requested_jobs': len(jobs), 'completed_jobs': [],
              'processing': 'Preview applies one constant gain only when peak exceeds 0.95. No filtering, limiting, padding, or sample selection. Raw diagnostics retained.',
              'timing_note': 'diagnostic_job_seconds includes inference, diagnostics, statistics, and audio writes; it is not pure generation time or RTF.',
              'human_quality_confirmed': False}
    output.mkdir(parents=True)
    for row in rows:
        job = row['job']
        _, raw, rate, artifact = read_verified_audio(source, row)
        peak = float(np.abs(raw).max())
        gain = min(1., .95 / max(peak, 1e-12))
        preview = raw * gain
        target = output / (job['job_id'] + '.wav')
        sf.write(target, preview, rate, subtype='FLOAT')
        exported = {'job_id': job['job_id'], 'path': target.name, 'sha256': file_hash(target),
            'seed': job['seed'], 'sample_rate': rate, 'channels': raw.shape[1], 'duration_seconds': len(raw) / rate,
            'frames': len(raw), 'finite': True, 'diagnostic_job_seconds': row['elapsed_seconds'],
            'peak_amplitude': float(np.abs(preview).max()), 'rms_amplitude': float(np.sqrt(np.mean(preview.astype('float64') ** 2))),
            'raw_sha256': artifact['sha256'], 'raw_peak_amplitude': peak, 'preview_constant_gain': gain,
            'raw_overrange_fraction': float(np.mean(np.abs(raw) > 1))}
        for field in ('generation_seconds', 'generation_timing_scope', 'generation_metadata'):
            if field in row:
                exported[field] = deepcopy(row[field])
        result['completed_jobs'].append(exported)
        write_json(output / 'run.json', result)
    result.update(status='complete', finished_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / 'run.json', result)
    return {'output': str(output), 'clips': len(jobs), 'source_sha256': file_hash(source)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--experiment-name', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.experiment_name), ensure_ascii=False))
