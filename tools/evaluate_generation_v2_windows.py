"""Explicit full-coverage 5 s CLAP windows, never presented as listening scores."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from animal_voice.common import file_hash, write_json
from animal_voice.evaluation import ClapScorer, analyze_audio_file
from generation_v2_validation import load_diagnostic, read_verified_audio, validate_metrics, window_layout


def evaluate_sources(sources, output, scorer):
    import numpy as np
    import soundfile as sf
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    loaded = [load_diagnostic(value) for value in sources]
    if not loaded or len({source for source, _, _ in loaded}) != len(loaded):
        raise ValueError('Evaluation sources must be nonempty and unique')
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {'schema_version': 'animal-voice-window-evaluation-v2', 'status': 'running',
              'created_at': datetime.now(timezone.utc).isoformat(), 'evaluator': scorer.provenance,
              'window_seconds': 5, 'stride_seconds': 5, 'partial_tail': 'included without padding',
              'limitations': ['CLAP is a semantic proxy, not a metallic-artifact or naturalness judge.',
                              'TangoFlux uses CLAP-ranked training preferences; CLAP is not an independent quality judge for its comparison.',
                              'All planned windows are included. No best-seed or best-window selection.'], 'runs': []}
    for source, report, rows in loaded:
        run = {'source': str(source), 'source_sha256': file_hash(source), 'plan_sha256': report['plan_sha256'],
               'expected_jobs': len(report['plan']['jobs']), 'config': report['config'], 'clips': []}
        for row in rows:
            job = row['job']
            path, audio, rate, artifact = read_verified_audio(source, row)
            metrics = analyze_audio_file(path, expected_duration=job['duration_seconds'], expected_sample_rate=artifact['sample_rate'])
            validate_metrics(metrics, artifact)
            layout, coverage = window_layout(len(audio), rate)
            windows = []
            with tempfile.TemporaryDirectory(prefix='.v2-eval-', dir=output.parent) as tmp:
                for window in layout:
                    start, end = window['start_frame'], window['end_frame']
                    target = Path(tmp) / 'window.wav'
                    sf.write(target, audio[start:end], rate, subtype='FLOAT')
                    scores = scorer.score(target, job['prompt'], target_label=job['label'])
                    windows.append({**scores, **window})
            run['clips'].append({'job': job, 'raw_sha256': artifact['sha256'], 'metrics': metrics, 'windows': windows,
                                 'coverage': coverage,
                                 'mean_prompt_cosine': float(np.mean([w['cosine_similarity'] for w in windows]))})
            print(json.dumps({'run': source.parent.name, 'completed': len(run['clips']), 'total': len(rows)}), flush=True)
        run['coverage'] = {'expected_jobs': len(rows), 'completed_jobs': len(run['clips']),
                           'expected_frames': sum(clip['coverage']['expected_frames'] for clip in run['clips']),
                           'covered_frames': sum(clip['coverage']['covered_frames'] for clip in run['clips']),
                           'window_count': sum(len(clip['windows']) for clip in run['clips']), 'all_planned_jobs_covered': True}
        result['runs'].append(run)
        write_json(output, result)
    result['status'] = 'complete'
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    # Reject an incomplete plan before loading the expensive scoring model.
    for value in args.source:
        load_diagnostic(value)
    config = json.loads((ROOT / 'configs/clap_evaluator.json').read_text(encoding='utf-8'))
    scorer = ClapScorer(str(ROOT / config['local_model_dir']), revision=config['revision'],
                        expected_model_sha256=config['expected_weight_sha256'])
    evaluate_sources(args.source, args.output, scorer)


if __name__ == '__main__':
    main()
