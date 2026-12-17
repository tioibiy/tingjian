"""Resolve public publisher URLs locally; download verified blobs on the lab host.

No account/token, access-gated files, mirrors, or global proxy changes are used.
Ephemeral publisher CDN URLs are passed through SSH stdin and never logged.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import urllib.request
from urllib.parse import quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = 'tingjian'


REMOTE_PROGRAM = r'''
import base64,hashlib,json,shutil,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
root=Path(__file__).resolve().parents[1]
payload=json.load(sys.stdin)
destination=(root/payload['destination']).resolve()
if not destination.is_relative_to(root/'models'): raise ValueError('Invalid model destination')
destination.mkdir(parents=True,exist_ok=True)
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''): h.update(chunk)
 return h.hexdigest()
reuse_root=(root/payload['reuse_from']).resolve() if payload.get('reuse_from') else None
if reuse_root and not reuse_root.is_relative_to(root/'models'): raise ValueError('Invalid reuse folder')
def fetch(item):
 target=(destination/item['file']).resolve()
 if not target.is_relative_to(destination): raise ValueError('Invalid file path')
 target.parent.mkdir(parents=True,exist_ok=True)
 expected=item['sha256']; size=item['bytes']; started=time.monotonic()
 if target.exists() and target.stat().st_size==size and digest(target)==expected:
  return {'file':item['file'],'bytes':size,'sha256':expected,'cached':True}
 reused=False
 if reuse_root:
  source=(reuse_root/item['file']).resolve()
  if source.is_relative_to(reuse_root) and source.exists() and source.stat().st_size==size and digest(source)==expected:
   shutil.copyfile(source,target); reused=True
 if not reused:
  part=target.with_name(target.name+'.part')
  if 'inline' in item:
   part.write_bytes(base64.b64decode(item['inline']))
  else:
   parsed=urlparse(item['url'])
   if parsed.scheme!='https' or not (parsed.hostname or '').endswith('.hf.co'): raise ValueError('Invalid publisher CDN')
   opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
   offset=part.stat().st_size if part.exists() else 0
   if offset>size: raise ValueError('Oversized partial file')
   if offset<size:
    headers={'Range':f'bytes={offset}-'} if offset else {}
    response=opener.open(urllib.request.Request(item['url'],headers=headers),timeout=90)
    if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
     response.close(); raise ValueError('Resume range not honored')
    last=offset
    with response,part.open('ab' if offset else 'wb') as stream:
     while True:
      chunk=response.read(8*1024*1024)
      if not chunk: break
      stream.write(chunk); offset+=len(chunk)
      if offset-last>256*1024*1024:
       print(json.dumps({'file':item['file'],'downloaded_mib':round(offset/2**20),'seconds':round(time.monotonic()-started)}),flush=True);last=offset
  if part.stat().st_size!=size or digest(part)!=expected: raise ValueError('Publisher hash/size mismatch')
  part.replace(target)
 print(json.dumps({'file':item['file'],'complete':True,'bytes':size,'reused':reused}),flush=True)
 return {'file':item['file'],'bytes':size,'sha256':expected,'official_sha256':item.get('official_sha256'),'reused':reused}
with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(fetch,payload['files']))
manifest={'repo':payload['repo'],'revision':payload['revision'],'source_url':'https://huggingface.co/'+payload['repo'],'files':results}
(destination/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'complete':True,'files':len(results),'total_bytes':sum(x['bytes'] for x in results),'destination':str(destination)}),flush=True)
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--destination',required=True)
    parser.add_argument('--include',action='append',required=True,help='Exact publisher file, or prefix ending in /')
    parser.add_argument('--reuse-from')
    parser.add_argument('--host',required=True,help='SSH alias for a host with ~/tingjian/tools/')
    parser.add_argument('--proxy')
    args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',args.host):
        parser.error('Specify a host alias from your local SSH config')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',args.repo) or not re.fullmatch(r'[0-9a-f]{40}',args.revision):
        parser.error('Use a repository and a fixed 40-character commit')
    for folder in [args.destination]+([args.reuse_from] if args.reuse_from else []):
        path=PurePosixPath(folder)
        if path.is_absolute() or '..' in path.parts or path.parts[0]!='models': parser.error('Folders must be under project models/')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':args.proxy,'https':args.proxy} if args.proxy else None))
    with opener.open(f'https://huggingface.co/api/models/{args.repo}/revision/{args.revision}?blobs=true',timeout=45) as response:
        metadata=json.load(response)
    if metadata.get('gated') not in (None,False) or metadata.get('private') or metadata.get('sha')!=args.revision:
        raise ValueError('Only the exact public, ungated revision is supported')
    items=[item for item in metadata['siblings'] if any(item['rfilename']==wanted or wanted.endswith('/') and item['rfilename'].startswith(wanted) for wanted in args.include)]
    if not items: raise ValueError('No matching files')
    for wanted in args.include:
        if not any(item['rfilename']==wanted or wanted.endswith('/') and item['rfilename'].startswith(wanted) for item in items):
            raise ValueError(f'Missing publisher file: {wanted}')
    def resolve(item):
        name=item['rfilename']
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts: raise ValueError('Unsafe publisher path')
        url=f'https://huggingface.co/{args.repo}/resolve/{args.revision}/{quote(name)}'
        expected=item.get('lfs',{}).get('sha256')
        result={'file':name,'bytes':item['size']}
        if expected and item['size']>1024*1024:
            with opener.open(urllib.request.Request(url,method='HEAD'),timeout=60) as response: resolved=response.geturl()
            parsed=urlparse(resolved)
            if parsed.scheme!='https' or not (parsed.hostname or '').endswith('.hf.co'): raise ValueError('Publisher did not return its public CDN')
            result.update(url=resolved,sha256=expected,official_sha256=expected)
        else:
            with opener.open(url,timeout=60) as response: data=response.read()
            if len(data)!=item['size']: raise ValueError(f'{name}: length mismatch')
            sha=hashlib.sha256(data).hexdigest()
            if expected and sha!=expected: raise ValueError(f'{name}: SHA256 mismatch')
            git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if not expected and item.get('blobId') and git_blob!=item['blobId']: raise ValueError(f'{name}: Git blob mismatch')
            result.update(inline=base64.b64encode(data).decode(),sha256=sha,official_sha256=expected)
        return result
    with ThreadPoolExecutor(max_workers=3) as pool: files=list(pool.map(resolve,items))
    reports=ROOT/'reports';reports.mkdir(exist_ok=True)
    inventory=reports/(args.repo.replace('/','_')+'_source_metadata.json')
    inventory.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    script=reports/'remote_public_blob_fetch.py'
    script.write_text(REMOTE_PROGRAM,encoding='utf8')
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=15',str(script),args.host+':'+REMOTE_ROOT+'/tools/remote_public_blob_fetch.py'],check=True)
    payload={'repo':args.repo,'revision':args.revision,'destination':args.destination,'reuse_from':args.reuse_from,'files':files}
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',args.host,'python3 '+REMOTE_ROOT+'/tools/remote_public_blob_fetch.py'],input=json.dumps(payload).encode())
    if result.returncode: raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
