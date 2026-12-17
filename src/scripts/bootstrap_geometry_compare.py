"""Acquire pinned Pi3X weights with resumable official mirror download."""
import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from bootstrap_assets import resume_download,sha256
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
REV='bb1deea4d7423de5b30691739cb451a3f57dc1d5'
SHA='69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a'
def main():
    d=json.loads((ROOT/'envs/research-proxy/proxy_env.json').read_text())
    if 'environment' in d:d=d['environment']
    for k,v in d.items():
        if k.lower() in {'http_proxy','https_proxy','all_proxy','no_proxy'}:os.environ[k]=str(v)
    out=ROOT/'outputs/geometry_compare_4scenes';out.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'models/pi3x/model.safetensors';dest.parent.mkdir(parents=True,exist_ok=True)
    report={'repository':'yyfz233/Pi3X','revision':REV,'sha256_expected':SHA,'path':str(dest)}
    try:
        if not dest.exists():
            urls=[f'{host}/yyfz233/Pi3X/resolve/{REV}/model.safetensors' for host in ['https://hf-mirror.com','https://huggingface.co']]
            part,url=resume_download(urls,dest,out/'pi3x_download.log',expected_sha256=SHA)
            if part.stat().st_size!=5440325620 or sha256(part)!=SHA:raise RuntimeError('Pi3X checksum mismatch')
            part.replace(dest);report['download_source']=url
        digest=sha256(dest)
        if digest!=SHA:raise RuntimeError('Existing Pi3X checksum mismatch')
        report.update(status='ready',bytes=dest.stat().st_size,sha256=digest)
    except Exception as e:report.update(status='failed',error=str(e))
    (out/'pi3x_asset.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if report['status']!='ready':raise SystemExit(2)
if __name__=='__main__':main()
