import json
from pathlib import Path
import tempfile
import unittest

from animal_voice.benchmark import make_benchmark
from animal_voice.common import file_hash
from animal_voice.planning import make_plan,validate_plan
from animal_voice.runner import resolve_local_sa3

ROOT=Path(__file__).resolve().parents[1]

class LocalModelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'tests')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'t5gemma-b-b-ul2').mkdir()
        self.config=json.loads((ROOT/'configs/stable_audio_3_base_local.json').read_text())
        self.config['local_model_dir']=str(self.root)
        names=['model.safetensors','model_config.json','t5gemma-b-b-ul2/model.safetensors','t5gemma-b-b-ul2/config.json','t5gemma-b-b-ul2/tokenizer.json']
        for name in names: (self.root/name).write_bytes(b'test fixture not real weights')
        (self.root/'model_config.json').write_text(json.dumps({'model':{'conditioning':{'configs':[{'type':'t5gemma','config':{'repo_id':'publisher/gated-product','subfolder':'t5gemma-b-b-ul2'}}]}}}))
        self.manifest={'repo':'stabilityai/stable-audio-3-small-sfx-base','revision':self.config['revision'],'files':[{'file':name,'sha256':file_hash(self.root/name)} for name in names]}
        self.save()

    def save(self):
        (self.root/'download_manifest.json').write_text(json.dumps(self.manifest))

    def test_local_version_and_offline_text_path(self):
        validate_plan(make_plan(make_benchmark(),self.config))
        original=(self.root/'model_config.json').read_bytes()
        cfg,path,provenance=resolve_local_sa3(self.config)
        self.assertEqual(cfg['model']['conditioning']['configs'][0]['config']['repo_id'],str(self.root.resolve()))
        self.assertEqual((self.root/'model_config.json').read_bytes(),original)
        self.assertEqual(provenance['resolved_revision'],self.config['revision'])

    def test_tampered_weights_rejected(self):
        (self.root/'model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'摘要'): resolve_local_sa3(self.config)

    def test_revision_mismatch_rejected(self):
        self.config['revision']='0'*40
        with self.assertRaisesRegex(ValueError,'版本'): resolve_local_sa3(self.config)

    def test_small_and_medium_manifests_cannot_be_interchanged(self):
        self.config['model_id']='medium-base'
        with self.assertRaisesRegex(ValueError,'版本'): resolve_local_sa3(self.config)
        self.manifest['repo']='stabilityai/stable-audio-3-medium-base';self.save()
        _,_,provenance=resolve_local_sa3(self.config)
        self.assertEqual(provenance['source_repo'],self.manifest['repo'])
        self.config['model_id']='small-sfx-base'
        with self.assertRaisesRegex(ValueError,'版本'): resolve_local_sa3(self.config)

    def test_base_cannot_be_reported_as_posttrained(self):
        self.config['model_id']='small-sfx'
        with self.assertRaisesRegex(ValueError,'后训练'): resolve_local_sa3(self.config)

    def test_manifest_path_escape_rejected(self):
        self.manifest['files'].insert(0,{'file':'../outside','sha256':'0'*64});self.save()
        with self.assertRaisesRegex(ValueError,'越界'): resolve_local_sa3(self.config)

    def test_required_encoder_files_not_optional(self):
        self.manifest['files']=[i for i in self.manifest['files'] if i['file']!='t5gemma-b-b-ul2/tokenizer.json'];self.save()
        with self.assertRaisesRegex(ValueError,'缺少'): resolve_local_sa3(self.config)

if __name__=='__main__': unittest.main()
