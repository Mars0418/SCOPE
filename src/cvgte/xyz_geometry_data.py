"""Independent GT-free DA3 candidate cache; no legacy eye/depth cache is read."""
import argparse, hashlib, json, os, sys, time, traceback
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
from .training import atomic_json, file_hash, read_jsonl, label_arrays
from .xyz_data import input_cache, load_images
from .sampling import unproject_depth, paired_seed
from .model_xyz_geometry import INPUT_KEYS

ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUTPUT = ROOT/'outputs/dino_xyz_geometry_gt_v1'
DIRECT = ROOT/'outputs/dino_xyz_v1'
DEPTH_SIZE = 128
CANDIDATE_COUNT = 2048

def candidates_from_depth(inputs,depth,valid,sample_id):
    origin,scale = inputs['world_origin'],float(inputs['world_scale'])
    k = inputs['K'].copy(); k[:,:2]*=DEPTH_SIZE/448
    clouds=[]
    for i in range(len(depth)):
        points = unproject_depth(depth[i]*scale,k[i],inputs['RT'][i])
        cloud = points[valid[i]&np.isfinite(points).all(-1)]
        if len(cloud): clouds.append(cloud)
    centers = -np.einsum('vji,vj->vi',inputs['RT'][...,:3],inputs['RT'][...,3])
    centers=(centers-origin)/scale
    merged = np.concatenate(clouds) if clouds else np.empty((0,3))
    normalized = (merged-origin)/scale
    good = np.isfinite(normalized).all(-1)&(np.abs(normalized)<=8).all(-1)
    excluded_surface_count=int((~good).sum())
    merged,normalized = merged[good],normalized[good]
    if len(normalized):
        low=np.minimum(np.percentile(normalized,1,axis=0),centers.min(0))
        high=np.maximum(np.percentile(normalized,99,axis=0),centers.max(0))
    else:
        low,high=centers.min(0),centers.max(0)
    low=np.maximum(-8,np.minimum(low,-2.5)-.25)
    high=np.minimum(8,np.maximum(high,2.5)+.25)
    seed=paired_seed(sample_id,0,42)%2147483647
    rng=np.random.default_rng(seed)
    surface_count=min(CANDIDATE_COUNT//2,len(merged))
    if surface_count:
        # Uniform all-cloud sampling; no head/gaze likelihood selects candidate positions.
        idx=rng.choice(len(merged),surface_count,replace=False)
        surface=merged[idx].astype(np.float32)
    else: surface=np.empty((0,3),np.float32)
    free_count=CANDIDATE_COUNT-surface_count
    sobol=torch.quasirandom.SobolEngine(3,scramble=True,seed=int(seed)).draw(free_count).numpy()
    free=((low+(high-low)*sobol)*scale+origin).astype(np.float32)
    points=np.concatenate((surface,free))
    source=np.r_[np.ones(surface_count),np.zeros(free_count)].astype(np.float32)
    return points,source,dict(bounds_normalized=[low.tolist(),high.tolist()],surface_points=surface_count,
        free_points=free_count,valid_surface_pixels=int(valid.sum()),seed=int(seed),GT_input=False,
        surface_excluded_by_numerical_clip=excluded_surface_count)

class PoseConditionedDA3:
    def __init__(self):
        sys.path.insert(0,str(ROOT/'src/vendor/depth-anything-3/src'))
        from depth_anything_3.api import DepthAnything3
        self.model=DepthAnything3.from_pretrained(str(ROOT/'models/da3-large-1.1'),local_files_only=True)
        self.model.requires_grad_(False).eval().cuda()

    @torch.inference_mode()
    def infer(self,images,inputs):
        ext=np.tile(np.eye(4,dtype=np.float32),(6,1,1));ext[:,:3]=inputs['RT']
        prediction=self.model.inference(images,extrinsics=ext,intrinsics=inputs['K'],
            align_to_input_ext_scale=True,process_res=336,process_res_method='upper_bound_resize',
            export_dir=None,infer_gs=False)
        raw_depth=np.asarray(prediction.depth,np.float32)
        returnedK=np.asarray(prediction.intrinsics,np.float32)
        returnedRT=np.asarray(prediction.extrinsics,np.float32)[:,:3]
        if not np.isfinite(returnedRT).all() or not np.allclose(returnedRT,inputs['RT'],atol=1e-3,rtol=1e-4):
            raise ValueError('DA3 export did not preserve input raw-scale extrinsics')
        confidence=np.asarray(prediction.conf,np.float32) if prediction.conf is not None else np.ones_like(raw_depth)
        depths=[];valids=[];confidences=[]
        yy,xx=np.mgrid[:DEPTH_SIZE,:DEPTH_SIZE]
        pixels=np.stack((xx,yy,np.ones_like(xx)),-1).astype(np.float32)
        out_hw=raw_depth.shape[-2:]
        k128=inputs['K'].copy();k128[:,:2]*=DEPTH_SIZE/448
        for i in range(6):
            homogeneous=pixels@np.linalg.inv(k128[i]).T@returnedK[i].T
            uv=homogeneous[...,:2]/homogeneous[...,2:]
            mapx,mapy=uv[...,0].astype(np.float32),uv[...,1].astype(np.float32)
            d=cv2.remap(raw_depth[i],mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            c=cv2.remap(confidence[i],mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=np.isfinite(d)&(d>0)&np.isfinite(c)&(mapx>=0)&(mapx<out_hw[1])&(mapy>=0)&(mapy<out_hw[0])
            if valid.any():
                lo,hi=np.percentile(c[valid],[10,90]);valid&=c>=lo
                normalized_conf=np.clip((c-lo)/max(hi-lo,1e-6),0,1)
                delta=np.maximum(np.abs(np.diff(d,axis=0,prepend=d[:1])),np.abs(np.diff(d,axis=1,prepend=d[:,:1])))
                valid&=delta<=.05*np.maximum(d,1e-8)
            else: normalized_conf=np.zeros_like(c)
            depths.append(np.where(valid,d/float(inputs['world_scale']),0).astype(np.float32))
            valids.append(valid);confidences.append(np.where(valid,normalized_conf,0).astype(np.float32))
        audit=dict(model='DA3-LARGE-1.1',alignment='align_to_input_ext_scale=True; camera-only scale',
            coordinate_unit='raw_calibration_unit',GT_input=False,process_res=336,cache_size=DEPTH_SIZE,
            input_RT_sha256=hashlib.sha256(inputs['RT'].tobytes()).hexdigest(),
            returned_RT_max_error=float(np.abs(returnedRT-inputs['RT']).max()),
            returned_K=returnedK.tolist(),returned_depth_hw=list(out_hw),
            normalized_depth='camera Z / original camera-baseline scale',valid_fraction=float(np.mean(valids)),
            filtering='confidence lower10pct and local relative depth edge5pct; candidates retain free fallback')
        return np.stack(depths),np.stack(valids),np.stack(confidences),audit

def prepare(output=OUTPUT,smoke=False):
    output=Path(output);(output/'geometry_cache').mkdir(parents=True,exist_ok=True)
    records=read_jsonl(DIRECT/'manifest.jsonl')
    if smoke: records=[r for r in records if r['split']=='train'][:8]
    prior=json.loads((DIRECT/'comparison.json').read_text())
    assets=json.loads((ROOT/'outputs/assets/manifest.json').read_text())
    prov=dict(version='GT_geometry_candidate_v1',source_manifest_sha256=file_hash(DIRECT/'manifest.jsonl'),
        da3_sha256=assets['assets']['da3']['sha256'],source_sha256=file_hash(Path(__file__)),
        candidate_count=CANDIDATE_COUNT,depth_size=DEPTH_SIZE,GT_input=False,
        policy='Only image, input calibration and normalization; no head/gaze/eye used for positions')
    digest=hashlib.sha256(json.dumps(prov,sort_keys=True).encode()).hexdigest()
    previous=output/'geometry_provenance.json'
    if previous.exists() and json.loads(previous.read_text())['digest']!=digest:
        raise RuntimeError('Geometry cache implementation changed; use new cache version')
    atomic_json(previous,dict(prov,digest=digest))
    network=None;ready=[];failed=[]
    for r in records:
        started=time.time();dest=output/'geometry_cache'/(r['sample_id'].replace('/','__')+'.npz')
        inp=input_cache(r['cache_path'])
        if dest.exists():
            with np.load(dest) as a:
                if str(a['provenance_digest'])!=digest: raise RuntimeError('Existing depth cache changed')
                audit=json.loads(str(a['audit_json']))
        else:
            try:
                if network is None: network=PoseConditionedDA3()
                depth,valid,conf,audit=network.infer(load_images(r,inp),inp)
            except Exception as e:
                # Keep sample/input scene; label masks are untouched by unreliable depth.
                shape=(6,DEPTH_SIZE,DEPTH_SIZE)
                depth=np.zeros(shape,np.float32);valid=np.zeros(shape,bool);conf=np.zeros(shape,np.float32)
                audit=dict(model='DA3-LARGE-1.1',GT_input=False,valid_fraction=0.,fallback=str(e),traceback=traceback.format_exc())
                failed.append(dict(sample_id=r['sample_id'],error=str(e)))
                if network is not None: torch.cuda.empty_cache()
            points,source,candidate_audit=candidates_from_depth(inp,depth,valid,r['sample_id'])
            audit['candidates']=candidate_audit
            tmp=dest.with_suffix('.npz.part')
            with tmp.open('wb') as handle:
                np.savez_compressed(handle,depth=depth,depth_valid=valid,depth_confidence=conf,
                    candidate_xyz=points,candidate_surface=source,audit_json=np.array(json.dumps(audit)),
                    provenance_digest=np.array(digest))
            os.replace(tmp,dest)
        ready.append(dict(r,geometry_cache_path=str(dest)))
        atomic_json(output/('prepare_smoke_progress.json' if smoke else 'prepare_progress.json'),
            dict(ready=len(ready),requested=len(records),failed_depth=len(failed),last=r['sample_id']))
        print(json.dumps(dict(prepared=len(ready),sample_id=r['sample_id'],seconds=time.time()-started,
            depth_valid_fraction=audit.get('valid_fraction'),fallback=audit.get('fallback'))),flush=True)
    prefix='smoke_' if smoke else ''
    dest=output/(prefix+'manifest.jsonl')
    with dest.with_suffix('.part').open('w') as handle:
        for row in ready: handle.write(json.dumps(row)+'\n')
    os.replace(dest.with_suffix('.part'),dest)
    result=dict(status='complete',counts={s:sum(r['split']==s for r in ready) for s in ('train','val','test')},
        depth_failures=failed,gt_labels2d_path=str(DIRECT/'prepare_summary.json'),
        coordinate_unit='raw_calibration_unit',provenance_digest=digest)
    atomic_json(output/(prefix+'prepare_summary.json'),result)
    return result

@lru_cache(maxsize=32)
def geometry_cache(path):
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k] for k in ('candidate_xyz','candidate_surface','depth','depth_valid','depth_confidence')}

class GeometryDataset:
    def __init__(self,records,labels_path=None):
        self.records=records
        ids={r['sample_id'] for r in records}
        self.labels={r['sample_id']:label_arrays(r) for r in read_jsonl(labels_path) if r['sample_id'] in ids} if labels_path else None
    def batch(self,indices,device):
        from .xyz_prior_data import cached_prior
        records=[self.records[int(i)] for i in indices]
        values=[]
        for r in records:
            prior=r.get('prior_cache_path') or str(ROOT/'outputs/gazelle_prior_v1/cache'/(r['sample_id'].replace('/','__')+'.npz'))
            values.append(dict(input_cache(r['cache_path']),**cached_prior(prior),**geometry_cache(r['geometry_cache_path'])))
        inputs={k:torch.from_numpy(np.stack([value[k] for value in values])).to(device) for k in INPUT_KEYS}
        labels={k:torch.from_numpy(np.stack([self.labels[r['sample_id']][k] for r in records])).to(device)
            for k in ('uv','location_valid','inout','inout_valid')} if self.labels is not None else None
        return inputs,labels,[r['sample_id'] for r in records]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();print(json.dumps(prepare(args.output,args.smoke)),flush=True)
if __name__=='__main__': main()
