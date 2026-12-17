"""Batches for C0500. Inputs come only from c0500 caches + frozen geometry/semantic stores; labels never enter inputs."""
from functools import lru_cache
import numpy as np,torch,json
from cvgte import factorial_train as ft,direction_swap_experiment as ds
from cvgte.training import read_jsonl
from .common import *
MV=('MVGT','MVGTi')   # 2026-11-07 (Mars): MVGTi = MVGT with E_input (RetinaFace mid-eye / head-box (.5,.4) fallback), 2150 frames
CK=('eye_xyz','local_frame','head_uv','head_point_valid','head_valid','head_metadata')

@lru_cache(maxsize=2)
def audit(dataset):
    a={r['sample_id']:r for r in read_jsonl(OUT/'inputs'/dataset/'audit.jsonl')}
    p=OUT/'inputs'/dataset/'audit_ray.jsonl'
    if p.exists():
        for r in read_jsonl(p):
            x=a[r['sample_id']]
            if dataset in MV:
                for f,v in r['folds'].items():x['folds'][f]['ray']=v
            elif 'ray' in r:x['ray']=r['ray']
    p=OUT/'inputs'/dataset/'audit_rayR.jsonl'   # Rayleigh ray pool sidecar (EgoBody, 2026-11-05)
    if p.exists():
        for r in read_jsonl(p):
            if dataset in MV:
                for f,v in r['folds'].items():a[r['sample_id']]['folds'][f]['rayR']=v
            else:a[r['sample_id']]['rayR']=r['rayR']
    p=OUT/'inputs'/dataset/'audit_visible.jsonl'   # R2 first-visible WSE pool (GFIEft, 2026-11-02)
    if p.exists() and dataset not in MV:
        for r in read_jsonl(p):a[r['sample_id']]['visible']=r['visible']
    return a
@lru_cache(maxsize=8)
def rows(dataset,fold):
    if dataset in MV:return ds.rows_for(fold)
    if dataset=='EgoBody':
        from . import egobody;return egobody.rows()
    from . import gfie
    return gfie.rows()
def usable(dataset,fold,pool,sid):
    a=audit(dataset).get(sid)
    if a is None or not a['usable']:return False,(a or {}).get('reason','missing_audit')
    if dataset in MV:
        x=a['folds'][fold].get(pool)
        if x is None:return False,'missing_'+pool+'_candidates'
        return x['usable'],None if x['usable'] else 'no_supported_candidate'
    x=a[pool];return x['usable'],None if x['usable'] else 'no_supported_candidate'
def cache(dataset,fold,sid):
    base=OUT/'inputs'/dataset/(fold if dataset in MV+('EgoBody',) else 'official')
    with np.load(base/'cache'/key(sid)) as z:c={k:z[k] for k in z.files}
    for sub in ['ray','visible','rayR']:
        r=base/sub/key(sid)
        if r.exists():
            with np.load(r) as z:c.update({k:z[k] for k in z.files})
    return c

@lru_cache(maxsize=8)
def ray_sigma(dataset,fold):
    """Train-split fitted half-normal sigma of the initial-direction error (deg), as used for ray candidate sampling."""
    j=load(OUT/'inputs'/dataset/'ray_sigma.json');return float(j[fold]['sigma_deg'] if dataset in MV else j['sigma_deg'])
class Dataset:
    def __init__(self,dataset,fold,spec,split,labels=True):
        self.dataset,self.fold,self.spec,self.split=dataset,fold,dict(spec,direction_weight=spec.get('direction_weight_'+dataset.lower(),spec.get('direction_weight',10.))),split
        self.rows=[r for r in rows(dataset,fold) if r['split']==split];self.labels=labels
        if labels:
            assert split in ['train','val']
            if dataset in MV:self.lab=ft.supervision_labels(fold,self.rows)
            elif dataset=='EgoBody':
                from . import egobody;self.lab=egobody.labels()
            else:
                from . import gfie;self.lab=gfie.labels()
    def usable_indices(self):
        return np.array([i for i,r in enumerate(self.rows) if usable(self.dataset,self.fold,self.spec['pool'],r['sample_id'])[0]],np.int64)
    def reason(self,sid):return usable(self.dataset,self.fold,self.spec['pool'],sid)[1]
    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices];items=[];pool=self.spec['pool']
        for row in chosen:
            sid=row['sample_id'];c=cache(self.dataset,self.fold,sid)
            if self.dataset in MV:
                with np.load(row['cache_path']) as z:x={k:z[k].copy() for k in ['K','RT','image_hw','depth_m','depth_valid']}
                sem=ft.ss.store('siglip2',sid)['semantic']
            elif self.dataset=='EgoBody':
                from . import egobody;x,sem=egobody.geometry(row,c)
            else:
                from . import gfie;x,sem=gfie.geometry(row,c)
            x.update({k:c[k] for k in CK})
            x.update(scene_scale_m=c['scene_scale_m'],direction_world=c['direction_world'],semantic=sem,
                     query_xyz_m=c[f'points_{pool}'],query_mask=c[f'mask_{pool}'])
            if self.spec.get('model')=='c6':x['ray_sigma_deg']=np.float32(ray_sigma(self.dataset,self.fold))
            assert x['query_mask'].any();items.append(x)
        n=max(len(x['query_mask']) for x in items)
        for x in items:
            s=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,n-s),(0,0)))
            x['query_mask']=np.pad(x['query_mask'],(0,n-s),constant_values=False)
        x={k:torch.from_numpy(np.stack([np.asarray(a[k]) for a in items])).to(device) for k in items[0]}
        y=None
        if self.labels:
            lab=[ft.label_arrays(self.lab[r['sample_id']]) for r in chosen]
            y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
        return x,y,[r['sample_id'] for r in chosen]

@lru_cache(maxsize=1)
def mvgt_eval_labels():
    return {json.loads(l)['sample_id']:json.loads(l) for l in open(ds.V2/'evaluation_only.jsonl')}
def eval_target_eye(dataset,row):
    """Test-time target and the dataset eye used for angles (same eye as the model input)."""
    if dataset in MV:
        lab=mvgt_eval_labels().get(row['sample_id'],{})
        if dataset=='MVGTi':
            with np.load(row['cache_path']) as z:eye=z['eye_xyz_m'].astype(float)   # E_input, the model's input eye
            return ds.valid_point(lab.get('target_3d',{})),eye
        return ds.valid_point(lab.get('target_3d',{})),ds.valid_point(lab.get('eye_3d',{}))
    return np.asarray(row['target_cm'],float),np.asarray(row['eye_cm'],float)
