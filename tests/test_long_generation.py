"""Duration safety: one source of limits, legacy compatibility, finite bounds."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from animal_voice.benchmark import make_benchmark, validate_jobs
from animal_voice.planning import make_plan, max_generation_duration, validate_config, validate_plan

ROOT = Path(__file__).resolve().parents[1]


class LongGenerationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/stable_audio_3_base_local.json').read_text())
        self.job = make_benchmark()[0]

    def test_legacy_plan_stays_unchanged(self):
        plan = make_plan(make_benchmark(), self.config)
        validate_plan(plan)
        self.assertEqual(max_generation_duration(self.config), 10)
        self.assertNotIn('max_duration_seconds', plan['config'])

    def test_native_long_duration_requires_explicit_configuration(self):
        self.job['duration_seconds'] = 120
        validate_jobs([self.job])
        with self.assertRaisesRegex(ValueError, '服务上限'):
            make_plan([self.job], self.config)
        self.config['max_duration_seconds'] = 120
        validate_plan(make_plan([self.job], self.config))

    def test_global_and_backend_limits_cannot_be_bypassed(self):
        self.config['max_duration_seconds'] = 30
        self.job['duration_seconds'] = 31
        with self.assertRaises(ValueError):
            make_plan([self.job], self.config)
        self.job['duration_seconds'] = 121
        with self.assertRaises(ValueError):
            validate_jobs([self.job])
        other = json.loads((ROOT / 'configs/audioldm2.json').read_text())
        other['max_duration_seconds'] = 120
        with self.assertRaises(ValueError):
            validate_config(other)

    def test_invalid_limit_is_rejected(self):
        for value in (True, 0, 121, float('nan'), float('inf'), '120'):
            with self.subTest(value=value):
                config = deepcopy(self.config)
                config['max_duration_seconds'] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_tangoflux_native_limit_and_unsupported_negative_prompt(self):
        config = json.loads((ROOT / 'configs/tangoflux_v2.json').read_text(encoding='utf-8'))
        config.update(model_id='declare-lab/TangoFlux', negative_prompt='', max_duration_seconds=30)
        self.job['duration_seconds'] = 30
        validate_plan(make_plan([self.job], config))
        self.job['duration_seconds'] = 31
        with self.assertRaisesRegex(ValueError, '服务上限'):
            make_plan([self.job], config)
        config['max_duration_seconds'] = 120
        with self.assertRaises(ValueError):
            validate_config(config)
        config.update(max_duration_seconds=30, negative_prompt='noise')
        with self.assertRaisesRegex(ValueError, '不支持'):
            validate_config(config)

    def test_medium_requires_pinned_local_files(self):
        config = dict(self.config, model_id='medium-base', max_duration_seconds=120)
        validate_config(config)
        config.pop('local_model_dir')
        config['revision'] = 'resolved-by-upstream'
        with self.assertRaisesRegex(ValueError, '本地权重'):
            validate_config(config)


if __name__ == '__main__':
    unittest.main()
