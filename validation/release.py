"""Offline checks for the repository and the one-file Pages artifact."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
def run(*args):
    subprocess.run(args, cwd=root, check=True)
def require(cond, msg):
    if not cond:
        raise ValueError(msg)

if __name__ == '__main__':
    require(json.loads((root/'wechat/project.config.json').read_text('utf8'))['appid']=='touristappid',
            'restore the placeholder WeChat ID')
    meta=json.loads((root/'public/examples.json').read_text('utf8'))
    media={root/'public'/r['path'] for r in meta}
    require(len(media)==8,'check example allowlist')
    require(all(r['license'] in ('CC BY 3.0','CC0 1.0','CC BY-NC-SA 4.0') and r['author'] and r['origin'].startswith('https://') for r in meta),'check credits')
    expected=json.loads((root/'validation/bird_results.json').read_text('utf8'))['index_sha256']
    require(expected==hashlib.sha256((root/'public/birds/index.js').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),'index hash changed')
    denied=re.compile(rb'wx[a-f0-9]{16}\b|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9_]+',re.I)
    tracked=subprocess.run(['git','ls-files','-z'],cwd=root,capture_output=True) if (root/'.git').is_dir() else None
    if tracked:tracked.check_returncode()
    files=[root/p.decode('utf8') for p in tracked.stdout.split(b'\0') if p] if tracked and tracked.stdout else root.rglob('*')
    for p in files:
        require(not p.is_symlink(),'symlink '+p.name)
        if not p.is_file() or '.git' in p.parts:continue
        require(p.suffix.lower() not in ('.wav','.mp3','.m4a','.flac','.ogg','.mp4','.mkv','.aac','.mov','.zip','.tar','.pt','.onnx','.pkl','.npz','.safetensors') or p in media,'review media '+p.name)
        require(not p.name.endswith('.private.config.json') and not p.name.startswith(('.env','tingjian-feedback-')),'review private file '+p.name)
        if p.suffix not in ('.png','.mp3','.wav','.pyc'):
            require(not denied.search(p.read_bytes()),'review possible private data in '+str(p.relative_to(root)))
    run(sys.executable,'-B','build_web.py')
    require({x.name for x in (root/'dist').iterdir()}=={'index.html'},'keep only index.html in dist')
    run('node','--test','validation/web.test.js','validation/bird.test.js')
    run('node','validation/tracks.test.js')
    run(sys.executable,'-B','validation/test_feedback.py')
    for test in ('test_pet_model','test_pet_subset','test_api','test_china_page','test_annotation_page'):
        run('node','wechat/tests/'+test+'.js')
    print('Local release checks passed.')
