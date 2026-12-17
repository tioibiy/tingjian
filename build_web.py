"""Assemble the offline HTML from a fixed list of local assets using only Python."""
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'public'
WX = ROOT / 'wechat' / 'miniprogram' / 'utils'


def read(path):
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError('unexpected input path')
    return path.read_text(encoding='utf-8-sig')


def bundle():
    examples = json.loads(read(WEB/'examples.json'))
    for row in examples:
        path = WEB/row['path']
        if path.is_symlink() or not path.resolve().is_relative_to(WEB) or path.suffix not in ('.mp3','.wav'):
            raise ValueError('unexpected media path')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('changed audio asset: ' + path.name)
        row['bytes'] = base64.b64encode(data).decode('ascii')
    weights = read(WX/'petWeights.js').split('module.exports = ',1)[1]
    json.loads(weights)
    model = read(WX/'petModel.js')
    if model.count("require('./petWeights')") != 1 or model.count('module.exports = ') != 1:
        raise ValueError('update model adapter')
    model = model.replace("require('./petWeights')",weights.strip()).replace('module.exports = ','window.TJPet = ')
    parts = ['window.examples = '+json.dumps(examples,ensure_ascii=False),
             ';(function(){\n'+model+'\n})()', read(WX/'tracks.js'),read(WEB/'birds/index.js'),
             read(WEB/'birds/search.js'),read(WEB/'core.js'),read(WEB/'app.js')]
    code = '\n;\n'.join(parts)
    if '</script' in code.lower():
        raise ValueError('unexpected script boundary')
    return read(WEB/'index.html').replace('/*__CSS__*/',read(WEB/'styles.css')).replace('/*__BUNDLE__*/',code)


if __name__ == '__main__':
    out = ROOT/'dist'/'index.html'
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(bundle().encode('utf8'))
    print(out.name, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())
