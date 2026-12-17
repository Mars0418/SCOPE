"""Full uniform/jitter support audit without reading gaze supervision."""
import json
import numpy as np
import torch
from cvgte.model import camera_project,sample_maps
from .common import OUT,rows,cache_path,atomic
from .data import queries

def main():
    torch.set_num_threads(2);records=[]
    for row in rows():
        with np.load(cache_path(row)) as z:a={k:z[k] for k in z.files}
        x={k:torch.from_numpy(np.asarray(a[k],np.float32))[None] for k in ['K','RT','image_hw','depth_m']}
        counts=[]
        for seed,epoch,jitter in [(42,0,False),(42,1,True),(43,1,True)]:
            q=torch.from_numpy(queries(a,row['sample_id'],seed,epoch,jitter))[None]
            uv,z,valid=camera_project(q,x['K'],x['RT'],x['image_hw'])
            surface=sample_maps(x['depth_m'][:,:,None],uv).squeeze(-1)
            valid&=torch.isfinite(surface)&(surface>0)
            counts.append(int(valid.any(1).sum()))
        records.append(dict(sample_id=row['sample_id'],counts=counts,lo=float(a['distance_interval_m'][0]),hi=float(a['distance_interval_m'][1]),
                            da3_finite_fallback=bool(a['frustum_was_unbounded'])))
    missing=[r for r in records if min(r['counts'])==0]
    summary=dict(status='passed' if not missing else 'failed',samples=len(records),missing=missing,
                 hi_metres_percentiles=np.percentile([r['hi'] for r in records],[0,50,90,95,99,100]).tolist(),
                 bounded_by_da3=sum(r['da3_finite_fallback'] for r in records),records=records)
    atomic(OUT/'input_support_audit.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)
    assert not missing,missing

if __name__=='__main__':main()
