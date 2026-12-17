"""Download the publisher's public base checkpoint at an exact revision.

This does not use a token, a mirror, or the gated post-trained repository.
Large files are checked against the SHA256 published by Hugging Face.
"""
import concurrent.futures
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
REPO = 'stabilityai/stable-audio-3-small-sfx-base'
REVISION = 'b332479a012f83c24c4381f331ce594284ec8a81'
DEST = ROOT / 'models' / 'stable-audio-3-small-sfx-base'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def fetch(item, direct_cdn=False):
    name=item['rfilename']
    target=DEST/name; target.parent.mkdir(parents=True,exist_ok=True)
    expected=item.get('lfs',{}).get('sha256')
    expected_size=item.get('size')
    if target.exists() and (not expected_size or target.stat().st_size==expected_size) and (expected is None or digest(target)==expected):
        return {'file':name,'bytes':target.stat().st_size,'sha256':digest(target),'cached':True}
    part=target.with_name(target.name+'.part')
    url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
    start=time.monotonic()
    opener=urllib.request.build_opener()
    if direct_cdn and expected:
        # Resolve only the publisher's public redirect through the configured
        # proxy; fetch its large immutable blob directly. Never log signed URLs.
        with opener.open(urllib.request.Request(url,method='HEAD'),timeout=45) as response:
            resolved=response.geturl()
        host=urlparse(resolved).hostname or ''
        if not host.endswith('.hf.co') or urlparse(resolved).scheme!='https':
            raise RuntimeError('Publisher did not return the expected HTTPS CDN')
        url=resolved
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    offset=part.stat().st_size if part.exists() else 0
    if expected_size and offset>=expected_size:
        if offset==expected_size and (not expected or digest(part)==expected):
            part.replace(target)
            return {'file':name,'bytes':offset,'sha256':digest(target),'official_sha256':expected}
        raise ValueError(f'{name}: existing partial file has invalid size or digest')
    headers={'Range':f'bytes={offset}-'} if offset else {}
    response=opener.open(urllib.request.Request(url,headers=headers),timeout=90)
    if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
        response.close()
        raise RuntimeError(f'{name}: server did not honor resume range')
    with response,part.open('ab' if offset else 'wb') as out:
        size=offset; report_at=offset+256*1024*1024
        while True:
            chunk=response.read(4*1024*1024)
            if not chunk: break
            out.write(chunk); size+=len(chunk)
            if size>=report_at:
                print(json.dumps({'file':name,'downloaded_mib':round(size/2**20),'seconds':round(time.monotonic()-start)}),flush=True)
                report_at+=256*1024*1024
    actual=digest(part)
    if expected and actual!=expected: raise ValueError(f'{name}: SHA256 mismatch')
    if expected_size and part.stat().st_size!=expected_size: raise ValueError(f'{name}: size mismatch')
    part.replace(target)
    print(json.dumps({'file':name,'complete':True,'bytes':target.stat().st_size}),flush=True)
    return {'file':name,'bytes':target.stat().st_size,'sha256':actual,'official_sha256':expected}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct-cdn',action='store_true',help='Resolve via configured proxy, fetch official large blobs directly')
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true',timeout=30) as r:
        metadata=json.load(r)
    if metadata.get('gated') not in (None,False): raise ValueError('This script only downloads the public base repository')
    (DEST/'source_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    items=[i for i in metadata['siblings'] if i['rfilename'] in ['LICENSE.md','LICENSE_GEMMA.md','NOTICE','README.md','model_config.json','model.safetensors'] or (i['rfilename'].startswith('t5gemma-b-b-ul2/') and not i['rfilename'].endswith('.gitattributes'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda item:fetch(item,args.direct_cdn),items))
    manifest={'repo':REPO,'revision':REVISION,'source_url':f'https://huggingface.co/{REPO}','files':results}
    (DEST/'download_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'complete':True,'files':len(results),'total_bytes':sum(i['bytes'] for i in results)}),flush=True)

if __name__=='__main__': main()
