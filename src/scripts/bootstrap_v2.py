"""Server-only, resumable acquisition of pinned MapAnything and RetinaFace assets."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap_assets import resume_download, sha256

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
REV = 'a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa'
SHA = '981f060c64664dff3272b5f5a823d350abe71a2f144444db4cfc325f3ed5a3a0'

def main():
    out = ROOT / 'outputs/assets'
    out.mkdir(parents=True, exist_ok=True)
    specs = {
        'mapanything': dict(path=ROOT/'models/map-anything/model.safetensors', size=4914062480, sha256=SHA,
            urls=[f'{host}/facebook/map-anything/resolve/{REV}/model.safetensors' for host in ['https://hf-mirror.com','https://huggingface.co']], revision=REV),
        'mapanything_config': dict(path=ROOT/'models/map-anything/config.json',
            urls=[f'{host}/facebook/map-anything/resolve/{REV}/config.json' for host in ['https://hf-mirror.com','https://huggingface.co']], revision=REV),
        'retinaface': dict(path=ROOT/'models/retinaface/detection_Resnet50_Final.pth',
            urls=['https://ghfast.top/https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth',
                  'https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth']),
    }
    report = {'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S'), 'assets':{}}
    for key,spec in specs.items():
        path=spec['path']
        def checked(p):
            if not p.is_file() or p.stat().st_size < 100: return False
            if spec.get('size') and p.stat().st_size != spec['size']: return False
            if spec.get('sha256') and sha256(p) != spec['sha256']: return False
            if key == 'mapanything_config': json.loads(p.read_text())
            if key == 'retinaface':
                import torch
                weights=torch.load(p,map_location='cpu',weights_only=True)
                if not isinstance(weights,dict) or not any('LandmarkHead' in k for k in weights):
                    raise RuntimeError('RetinaFace checkpoint does not contain landmark head')
            return True
        try:
            if not checked(path):
                part, source=resume_download(spec['urls'],path,out/(key+'.v2.download.log'))
                if not checked(part): raise RuntimeError('Downloaded asset verification failed')
                if path.exists(): raise RuntimeError('Existing invalid asset preserved; refusing overwrite')
                part.replace(path)
            report['assets'][key]={'status':'ready','path':str(path),'bytes':path.stat().st_size,
                'sha256':sha256(path),'revision':spec.get('revision'),'urls':spec['urls'],
                'verification':'official_lfs_sha256' if spec.get('sha256') else 'published_source_and_structure'}
        except Exception as e:
            report['assets'][key]={'status':'failed','reason':str(e),'path':str(path)}
        temp=out/'manifest_v2.json.tmp'
        temp.write_text(json.dumps(report,indent=2))
        os.replace(temp,out/'manifest_v2.json')
        print(key,report['assets'][key]['status'],flush=True)
    if any(v['status']!='ready' for v in report['assets'].values()): raise SystemExit(2)

if __name__=='__main__': main()
