"""Shared exo features, split-specific train-only fusion and angular WSE candidates."""
from __future__ import annotations
import argparse,collections,hashlib,json,time
from functools import lru_cache
import numpy as np
from .base import *
from .protocol import verify_training

@lru_cache(maxsize=1)
def manifest():return rows(OUT/'inputs.jsonl')
@lru_cache(maxsize=1)
def policy():return read(OUT/'protocol.json')['policy']
@lru_cache(maxsize=1)
def splits():return read(OUT/'splits.json')
@lru_cache(maxsize=1)
def target_table():return {r['sample_id']:r for r in rows(OUT/'labels.jsonl')}
def assigned(fold):
    values=splits()['assignment'][fold]
    return [dict(r,split=values[i],index=i) for i,r in enumerate(manifest())]
def candidates(row):return STORE/'candidates'/row['recording']/(stem(row['sample_id'])+'.npz')

def make_splits():
    from .device_index import verify_index
    verify_index()
    p=verify_training()['policy']
    assert list(splits()['assignment'])==p['folds'], 'device-eye v2 preserves parent split membership; no reshuffle'
    return read(OUT/'split_audit.json')

def calibrate():
    verify_training();assert read(OUT/'raw_prepared.json')['status']=='complete'
    data=manifest();audit={r['sample_id']:r for r in rows(OUT/'raw_audit.jsonl')};result={}
    for fold in policy()['folds']:
        norms=[x for r,s in zip(data,splits()['assignment'][fold]) if s=='train' and audit[r['sample_id']]['status']=='ready'
               for x in audit[r['sample_id']]['raw_norms']]
        assert norms and np.isfinite(norms).all()
        result[fold]=dict(r0=float(np.median(norms)),training_views=len(norms),source='ready train samples only')
    save(OUT/'r0.json',result)

def conditions_one(row,r0,raw=None):
    from cvgte.w_series import smooth_weights
    from cvgte.w7_inputs import local_frame
    from cvgte.w3_candidate_study import input_mask
    from experiments.gaze_interaction_v1.sampling import select
    d=raw_dir(row)
    if raw is None:
        with np.load(d/'geometry.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    eye=raw['eye_xyz'];ids=np.flatnonzero(raw['head_valid']);rt=raw['RT'];active=raw['view_present']
    dirs=raw['direction_views'][ids];norm=raw['raw_norms'][ids]
    centres=-np.einsum('vji,vj->vi',rt[ids,:,:3],rt[ids,:,3]);look=centres-eye
    look/=np.linalg.norm(look,axis=1,keepdims=True);cos=(dirs*look).sum(-1)
    scale=float(raw['scene_scale_m']);rows_out=[];cache={}

    for fi,fold in enumerate(policy()['folds']):
        alpha,qn,qa=smooth_weights(norm,cos,r0[fold]['r0'])
        direction=(alpha[:,None]*dirs).sum(0)
        if np.linalg.norm(direction)<1e-8:direction=dirs[int(np.argmax(alpha))]
        direction=(direction/np.linalg.norm(direction)).astype(np.float32);frame=local_frame(direction,rt[active])
        points,original,stats=select(raw['proposal_cloud'],eye,direction,raw['distance_interval_m'],scale,row['sample_id'],400)
        if len(points):
            assert policy()['noise_sigma_fraction']==0., 'N025 disabled by user on 2026-10-27'
            mask=input_mask(points,raw)
        else:mask=np.zeros(0,bool)
        meta=np.zeros((5,10),np.float32);meta[:,6:8]=raw['head_size'];meta[:,8]=raw['head_valid']
        meta[ids,:3]=dirs@frame;meta[ids,3]=np.log1p(norm);meta[ids,4]=qn;meta[ids,5]=qa;meta[ids,9]=1
        points=np.pad(points,((0,400-len(points)),(0,0)));mask=np.pad(mask,(0,400-len(mask)),constant_values=False)
        cache[f'p{fi}']=points;cache[f'm{fi}']=mask;cache[f'd{fi}']=direction;cache[f'f{fi}']=frame;cache[f'h{fi}']=meta
        rows_out.append(dict(fold=fold,supported=int(mask.sum()),selected=stats['selected'],pool=stats['pool']))
    return cache,rows_out

def prepare_candidates(shard=0,shards=64):
    verify_training();r0=read(OUT/'r0.json');values=[];started=time.time()
    for i,row in enumerate(manifest()[shard::shards]):
        meta=read(raw_meta(row));p=candidates(row)
        audit_path=p.with_suffix('.json')
        if audit_path.exists():
            record=read(audit_path)
            if record['status']=='ready':assert digest(p)==record['sha256']
        elif meta['status']!='ready':
            record=dict(sample_id=row['sample_id'],status='raw_input_rejected',reason=meta.get('reason'))
            save(audit_path,record)
        else:
            cache,counts=conditions_one(row,r0);p.parent.mkdir(parents=True,exist_ok=True)
            tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**cache);tmp.replace(p)
            record=dict(sample_id=row['sample_id'],status='ready',folds=counts,sha256=digest(p))
            save(audit_path,record)
        values.append(record)
        if (i+1)%10==0:
            progress=dict(done=i+1,total=len(manifest()[shard::shards]),seconds=time.time()-started,updated_utc=now())
            save(OUT/'candidate_shards'/f'progress_{shard:03}.json',progress);print('CANDIDATES',shard,json.dumps(progress),flush=True)
    jsonl(OUT/'candidate_shards'/f'audit_{shard:03}.jsonl',values)
    save(OUT/'candidate_shards'/f'complete_{shard:03}.json',dict(status='complete',samples=len(values)))

def finalize():
    verify_training();values=[];counts={f:{s:dict(total=0,usable=0) for s in ['train','val','test']} for f in policy()['folds']}
    for row_index,row in enumerate(manifest()):
        a=read(candidates(row).with_suffix('.json'));values.append(a)
        assert a['sample_id']==row['sample_id']
        support={x['fold']:x['supported'] for x in a.get('folds',[])}
        for fold in policy()['folds']:
            c=counts[fold][splits()['assignment'][fold][row_index]];c['total']+=1;c['usable']+=int(support.get(fold,0)>0)
    for fold,sets in counts.items():
        for s,c in sets.items():assert c['usable']>0,(fold,s,'no usable samples')
    jsonl(OUT/'candidate_audit.jsonl',values)
    save(OUT/'prepared.json',dict(status='complete',counts=counts,protocol_sha256=digest(OUT/'protocol.json'),
        candidate_audit_sha256=digest(OUT/'candidate_audit.jsonl'),completed_utc=now()))

@lru_cache(maxsize=1)
def audit():return {r['sample_id']:r for r in rows(OUT/'candidate_audit.jsonl')}
@lru_cache(maxsize=24)
def load_sample(sid,recording):
    row=dict(sample_id=sid,recording=recording)
    with np.load(raw_dir(row)/'geometry.npz') as z:
        raw={k:z[k] for k in z.files if k not in ['proposal_cloud','direction_views','raw_norms','head_size']}
    raw['semantic']=np.load(raw_dir(row)/'semantic.npy',allow_pickle=False)
    with np.load(candidates(row)) as z:condition={k:z[k] for k in z.files}
    return raw,condition

class Dataset:
    spec=dict(direction_weight=1.)
    def __init__(self,rows_,fold,labels=True):self.rows=rows_;self.fold=fold;self.labels=labels;self.fi=policy()['folds'].index(fold)
    def usable_indices(self):
        a=audit();ids=[]
        for i,r in enumerate(self.rows):
            q=a[r['sample_id']]
            if q['status']=='ready' and q['folds'][self.fi]['supported']>0:ids.append(i)
        return np.asarray(ids,np.int64)
    def batch(self,indices,device):
        import torch
        from cvgte.geometry import project
        xs=[];ys=[];ids=[]
        for i in indices:
            row=self.rows[int(i)];sid=row['sample_id'];a,c=load_sample(sid,row['recording']);k=self.fi
            x={key:a[key] for key in ['K','RT','image_hw','depth_m','depth_valid','eye_xyz','scene_scale_m','head_uv','head_point_valid','head_valid','semantic']}
            x.update(query_xyz_m=c[f'p{k}'],query_mask=c[f'm{k}'],direction_world=c[f'd{k}'],local_frame=c[f'f{k}'],head_metadata=c[f'h{k}'])
            assert x['query_mask'].any();xs.append(x);ids.append(sid)
            if self.labels:
                gt=np.asarray(target_table()[sid]['target_master_m'],np.float32);uv=np.zeros((5,2),np.float32);inside=np.zeros(5,bool)
                for v in np.flatnonzero(a['view_present']):
                    q,z=project(gt,a['K'][v],a['RT'][v]);q=q/448
                    uv[v]=np.nan_to_num(q,nan=-10.,posinf=10.,neginf=-10.)
                    inside[v]=z>0 and np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
                ys.append(dict(target_xyz=gt,target_valid=np.bool_(True),common_localization=np.bool_(inside.any()),
                    uv=uv,location_valid=inside,inout=inside.astype(np.float32),inout_valid=a['view_present']))
        x={k:torch.from_numpy(np.stack([r[k] for r in xs])).to(device) for k in xs[0]}
        y={k:torch.from_numpy(np.stack([r[k] for r in ys])).to(device) for k in ys[0]} if ys else None
        assert not {'target_xyz','target_master_m','gaze_gt_master_m','inout','recorded_distance_m'}&set(x)
        return x,y,ids

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['split','calibrate','candidates','finalize']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=64)
    a=p.parse_args()
    if a.stage=='split':make_splits()
    elif a.stage=='calibrate':calibrate()
    elif a.stage=='candidates':prepare_candidates(a.shard,a.shards)
    else:finalize()
if __name__=='__main__':main()
