
"""Authorized SAM3 assets; cached incomplete HF transfers are automatically resumed."""
import os,json,time,hashlib
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/geometry_compare_4scenes'
def main():
    proxy=json.loads((ROOT/'envs/research-proxy/proxy_env.json').read_text())
    proxy=proxy.get('environment',proxy)
    for k,v in proxy.items():
        if k.lower() in {'http_proxy','https_proxy','all_proxy','no_proxy'}:os.environ[k]=str(v)
    os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
    os.environ['HF_ENDPOINT']='https://huggingface.co'
    from huggingface_hub import HfApi,hf_hub_download
    api=HfApi()
    info=api.model_info('facebook/sam3',files_metadata=True,token=True)
    revision=info.sha
    weight=next(x for x in info.siblings if x.rfilename=='sam3.pt')
    expected=getattr(weight.lfs,'sha256',None) if weight.lfs else None
    report=dict(repository='facebook/sam3',revision=revision,filename=weight.rfilename,
        bytes_expected=weight.size,sha256_expected=expected,status='downloading',
        authentication='server stored token; secret never written to report')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'sam3_asset.json').write_text(json.dumps(report,indent=2))
    destination=ROOT/'models/sam3';destination.mkdir(parents=True,exist_ok=True)
    for attempt in range(6):
        try:
            p=Path(hf_hub_download('facebook/sam3','sam3.pt',revision=revision,token=True,local_dir=destination))
            digest=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
            sha=digest.hexdigest()
            if expected and sha!=expected:raise RuntimeError('Official LFS checksum mismatch')
            report.update(status='ready',path=str(p),bytes=p.stat().st_size,sha256=sha)
            (OUT/'sam3_asset.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(report),flush=True);return
        except Exception as e:
            print('DOWNLOAD_RETRY',attempt+1,type(e).__name__,flush=True)
            if attempt==5:
                report.update(status='failed',error_type=type(e).__name__)
                (OUT/'sam3_asset.json').write_text(json.dumps(report,indent=2))
                raise SystemExit(2)
            time.sleep(5)
if __name__=='__main__':main()
