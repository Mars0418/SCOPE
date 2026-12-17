
"""Isolated Pi3X surface-sampling ablation. GT-2D only; no pseudo supervision."""
import argparse,hashlib,json,os,sys,time,traceback
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import torch
from .training import read_jsonl,atomic_json,file_hash,seed_everything,model_arguments,loss_parameters,run_epoch,label_arrays
from .model import RayMarchingDecoder,self_supervised_loss,camera_project
from .evaluation import valid_point,metrics_for,summary
from .sampling import radial_interval
from .surface_sampling import queries,surface_proposals,rasterize_depth
from .reconstruction import JointPi3X,correspondence_filter,voxel_merge
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OLD=ROOT/'outputs/mvgt_preprocessed_full_v2'
OUT=ROOT/'outputs/surface_sampling_gt_pi3x'
STRATEGIES=['uniform','surface_mixed']
SCENES=['Commons','Kitchen','Lab','Shop']
def path(smoke=False):return OUT/('smoke' if smoke else 'full')
def records():return read_jsonl(OLD/'manifest.jsonl')
def configuration():
    c=json.loads((ROOT/'src/configs/mvgt_train_v2.json').read_text())
    c.update(geometry_backend='pi3x',experiment='GT2D_surface_sampling_pi3x',cache_version=3,
        supervision='GT2D_KL10_BCE1; no 3D GT training; no pseudo filtering',seed=42,
        sampling={'points_per_ray':48,'uniform_points':14,'surface_points':34,'max_clusters':8,
            'tube_angle_degrees':2,'tube_radius_scene_fraction':.005,
            'cluster_gap_scene_fraction':.02,'minimum_width_scene_fraction':.01,
            'fallback':'uniform on rays without proposals','evaluation':'deterministic quantile offsets'},
        preserved='cached v2 eyes/GaT/rays/DINO; no relaxed eye thresholds this ablation')
    return c
def provenance():
    return dict(code={f:file_hash(ROOT/'src/cvgte'/f) for f in ['surface_sampling.py','surface_experiment.py','reconstruction.py','model.py']},
        input_manifest_sha256=file_hash(OLD/'manifest.jsonl'),
        pi3x_weight=json.loads((ROOT/'outputs/geometry_compare_4scenes/pi3x_asset.json').read_text())['sha256'],
        config=configuration(),GT_input=False)
def prepare(scene,smoke=False,limit=None):
    directory=path(smoke)/'shards'/scene;directory.mkdir(parents=True,exist_ok=True)
    p=provenance();digest=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    previous=directory/'provenance.json'
    if previous.exists() and json.loads(previous.read_text())['sha256']!=digest:raise RuntimeError('New code/config: use new experiment directory')
    atomic_json(previous,dict(p,sha256=digest))
    selected=[r for r in records() if r['scene']==scene]
    if limit:
        groups=[[r for r in selected if r['split']==s] for s in ['train','val','test']]
        chosen=[]
        for i in range(limit):
            for g in groups:
                if i<len(g):chosen.append(g[i])
        selected=chosen[:limit]
    model=JointPi3X();successful=[];failed=[]
    for r in selected:
        dest=directory/'cache'/((r['sample_id'].replace('/','__'))+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
        started=time.time()
        try:
            if not dest.exists():
                with np.load(r['cache_path']) as a:
                    kept={k:a[k].copy() for k in ['K','RT','image_hw','scene_scale_m','eye_xyz_m','direction_world',
                        'rays_world','points_per_ray','head_available']}
                images=[];Ks=[]
                for v in r['views']:
                    im=cv2.cvtColor(cv2.imread(v['image']),cv2.COLOR_BGR2RGB)
                    k=np.array(v['K'],np.float32);k[0]*=448/v['width'];k[1]*=336/v['height']
                    im=cv2.resize(im,(448,336),interpolation=cv2.INTER_AREA)
                    images.append(cv2.undistort(im,k,np.array(v['distortion'],float),None,k));Ks.append(k)
                poses=np.tile(np.eye(4),(6,1,1));poses[:,:3]=kept['RT'];poses=np.linalg.inv(poses)
                geom=model.infer(np.stack(images),np.stack(Ks),poses)
                alignment=geom['alignment']
                if alignment['camera_center_relative_rms']>.1 or max(alignment['camera_rotation_error_degrees'])>10:
                    raise ValueError('Pi3X camera alignment failed')
                valid=geom['valid']&np.isfinite(geom['points']).all(-1)
                refined,support,consistency=correspondence_filter(geom['points'],valid,np.stack(Ks),poses)
                scale=float(kept['scene_scale_m'])
                interval=radial_interval(kept['eye_xyz_m'],geom['points'],valid,scale*.03,95)
                cloud,_=voxel_merge(geom['points'][refined],np.zeros((int(refined.sum()),3),np.uint8),scale*.002)
                if len(cloud)>50000:cloud=cloud[np.linspace(0,len(cloud)-1,50000,dtype=int)]
                centers,widths,counts=surface_proposals(kept['eye_xyz_m'],kept['rays_world'],cloud,scale,interval)
                depth,depth_valid=rasterize_depth(geom['points'],valid,kept['K'],poses,448,448)
                if not depth_valid.any():raise ValueError('empty official-camera depth raster')
                values=dict(kept,cache_version=np.int32(3),distance_interval_m=interval,
                    depth_m=depth.astype(np.float32),depth_valid=depth_valid,
                    surface_centers=centers,surface_widths=widths,surface_counts=counts,
                    proposal_cloud=cloud.astype(np.float32),geometry_alignment_json=np.array(json.dumps(alignment)),
                    consistency_json=np.array(json.dumps(consistency)),
                    geometry_depth_rule=np.array('native aligned Pi3X points; official-camera z-buffer across six views; no filling'),
                    feature_cache=np.array(r['cache_path']))
                tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,**values);tmp.replace(dest)
                del geom;torch.cuda.empty_cache()
            with np.load(dest) as a:
                metadata=dict(proposal_rays=int((a['surface_counts']>0).sum()),
                    surface_clusters=int(a['surface_counts'].sum()),proposal_cloud_points=len(a['proposal_cloud']),
                    depth_valid_fraction=float(a['depth_valid'].mean()))
            record=dict(r,cache_path=str(dest),feature_cache_path=r['cache_path'],cache_version=3,**metadata)
            successful.append(record)
            print(json.dumps(dict(sample_id=r['sample_id'],ready=len(successful),seconds=time.time()-started,**metadata)),flush=True)
        except Exception as e:
            failed.append(dict(sample_id=r['sample_id'],error=str(e),traceback=traceback.format_exc()))
            print('PREPROCESS_FAIL',r['sample_id'],str(e),flush=True);torch.cuda.empty_cache()
        atomic_json(directory/'progress.json',dict(ready=len(successful),failed=len(failed),expected=len(selected),last=r['sample_id']))
    for name,rows in [('manifest.jsonl',successful),('failures.jsonl',failed)]:
        (directory/name).write_text(''.join(json.dumps(x)+'\n' for x in rows))
    atomic_json(directory/'complete.json',dict(ready=len(successful),failed=len(failed),expected=len(selected)))
    if not successful:raise RuntimeError('No processed inputs')
@lru_cache(maxsize=64)
def arrays(p):
    with np.load(p) as a:return {k:a[k] for k in a.files}
@lru_cache(maxsize=64)
def semantic(p):
    with np.load(p) as a:return a['semantic'].copy()
def build_input(r,strategy,epoch=0,jitter=False):
    a=arrays(r['cache_path'])
    result={k:a[k].copy() for k in ['depth_m','depth_valid','K','RT','image_hw','scene_scale_m']}
    result['semantic']=semantic(r['feature_cache_path'])
    result['query_xyz_m']=queries(a,r['sample_id'],strategy,epoch,42,jitter)[0]
    return result
class Dataset:
    def __init__(self,rows,strategy,labels=None):
        self.rows=rows;self.strategy=strategy;self.labels=labels;self.epoch=0;self.jitter=False
    def set_epoch(self,epoch,jitter=False):self.epoch=epoch;self.jitter=jitter
    def batch(self,indices,device):
        chosen=[self.rows[int(i)] for i in indices]
        inputs=[build_input(r,self.strategy,self.epoch,self.jitter) for r in chosen]
        tensors={k:torch.from_numpy(np.stack([x[k] for x in inputs])).to(device) for k in inputs[0]}
        gt=None
        if self.labels is not None:
            lab=[label_arrays(self.labels[r['sample_id']]) for r in chosen]
            gt={k:torch.from_numpy(np.stack([x[k] for x in lab])).to(device) for k in lab[0]}
        return tensors,gt,[r['sample_id'] for r in chosen]
def allrows(smoke):return read_jsonl(path(smoke)/'manifest.jsonl')
def setup(smoke=False):
    directory=path(smoke);directory.mkdir(parents=True,exist_ok=True)
    labels={r['sample_id']:r for r in read_jsonl(OLD/'labels2d.jsonl')}
    rows=[];excluded=[]
    for scene in SCENES:
        for r in read_jsonl(directory/'shards'/scene/'manifest.jsonl'):
            if r['split']!='test' and not any(labels[r['sample_id']]['location_valid']):
                excluded.append(dict(sample_id=r['sample_id'],reason='no_GT2D_location'));continue
            # Same label-free input eligibility for both strategies.
            with torch.no_grad():
                ok=True
                for strategy in STRATEGIES:
                    inp=build_input(r,strategy)
                    q=torch.from_numpy(inp['query_xyz_m'])[None]
                    uv,z,valid=camera_project(q,torch.from_numpy(inp['K'])[None],torch.from_numpy(inp['RT'])[None],torch.from_numpy(inp['image_hw'])[None])
                    from .model import sample_maps
                    depth=sample_maps(torch.from_numpy(inp['depth_m'])[None,:,None],uv).squeeze(-1)
                    if not (valid&(depth>0)).any():ok=False
                if not ok:excluded.append(dict(sample_id=r['sample_id'],reason='no_input_projection_either_strategy'));continue
            rows.append(r)
    (directory/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    cfg=configuration();seed_everything(42)
    old_init=ROOT/'outputs/compare_full_v2/initial_state.pt'
    if not (directory/'initial_state.pt').exists():
        checkpoint=torch.load(old_init,map_location='cpu',weights_only=True)
        torch.save(checkpoint,directory/'initial_state.pt')
    (directory/'config.json').write_text(json.dumps(cfg,indent=2))
    atomic_json(directory/'protocol.json',dict(supervision='GT2D only; KL10+BCE1',counts={s:sum(r['split']==s for r in rows) for s in ['train','val','test']},
        excluded=excluded,manifest_sha256=file_hash(directory/'manifest.jsonl'),initial_sha256=file_hash(directory/'initial_state.pt'),
        GT_policy='2D GT availability only; no pseudo intersection, no GT cone/target filtering; 3D GT evaluation only',
        primary_endpoint='Kitchen 3D distance paired difference; 2D normalized and angle/AP secondary',
        strategies=STRATEGIES,source_manifest_sha256=file_hash(OLD/'manifest.jsonl')))
    print('SETUP',json.dumps(json.loads((directory/'protocol.json').read_text())),flush=True)
def coverage(smoke=False):
    directory=path(smoke);rows=allrows(smoke)
    labels={r['sample_id']:r for r in read_jsonl(OLD/'evaluation_only.jsonl')}
    details=[]
    for r in rows:
        a=arrays(r['cache_path']);target=valid_point(labels.get(r['sample_id'],{}).get('target_3d',{}))
        if target is None:continue
        row=dict(sample_id=r['sample_id'],scene=r['scene'],split=r['split'],scene_scale=float(a['scene_scale_m']),
            surface_proposal_rays=int((a['surface_counts']>0).sum()),ray_count=len(a['rays_world']))
        for strategy in STRATEGIES:
            q,_=queries(a,r['sample_id'],strategy)
            row[strategy]=float(np.linalg.norm(q-target,axis=-1).min())
            row[strategy+'_normalized']=row[strategy]/row['scene_scale']
        details.append(row)
    results={}
    for split in ['train','val','test']:
        selected=[r for r in details if r['split']==split]
        results[split]={s:summary([r[s+'_normalized'] for r in selected]) for s in STRATEGIES}
        results[split]['mixed_closer_fraction']=float(np.mean([r['surface_mixed']<r['uniform'] for r in selected])) if selected else None
    (directory/'coverage_details.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in details))
    atomic_json(directory/'coverage.json',dict(results=results,GT_usage='read-only evaluation; not used for proposals, sample eligibility or hyperparameter tuning',
        fallback_ray_fraction=float(np.mean([1-r['proposal_rays']/25 for r in rows])) if rows else None,
        success_rule='report measured results even if mixed worse; do not discard cone misses'))
    print('COVERAGE',json.dumps(results),flush=True)
def smoke_train():
    directory=path(True);cfg=configuration();seed_everything(42)
    rows=[r for r in allrows(True) if r['split']=='train'][:8]
    labels={r['sample_id']:r for r in read_jsonl(OLD/'labels2d.jsonl') if r['split']!='test'}
    init=torch.load(directory/'initial_state.pt',map_location='cpu',weights_only=True);reports={}
    for strategy in STRATEGIES:
        ds=Dataset(rows,strategy,labels);model=RayMarchingDecoder(**init['model_arguments']).cuda()
        model.load_state_dict(init['state_dict']);opt=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['learning_rate'])
        fixed,gt,ids=ds.batch(range(len(rows)),'cuda')
        with torch.no_grad():before=float(self_supervised_loss(model(fixed),gt,**loss_parameters(cfg))[0])
        for step in range(12):
            ds.set_epoch(step+1,True);inp,lab,_=ds.batch(range(len(rows)),'cuda')
            opt.zero_grad();pred=model(inp);loss,detail=self_supervised_loss(pred,lab,**loss_parameters(cfg));loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('nonfinite smoke')
            opt.step()
        with torch.no_grad():after=float(self_supervised_loss(model(fixed),gt,**loss_parameters(cfg))[0])
        reports[strategy]=dict(samples=ids,fixed_loss_before=before,fixed_loss_after=after,
            steps=12,source='GT2D only',probability_sum_max_error=float((pred['probabilities'].sum(-1)-1).abs().max()))
        del ds,model,opt;torch.cuda.empty_cache()
    atomic_json(directory/'smoke_training.json',reports);print(json.dumps(reports),flush=True)
    if any(r['fixed_loss_after']>=r['fixed_loss_before'] for r in reports.values()):raise RuntimeError('Smoke loss reduction gate failed')
def train(strategy):
    directory=path(False);dest=directory/strategy;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'run.json').exists() and json.loads((dest/'run.json').read_text())['status']=='complete':return
    cfg=configuration();seed_everything(42);rows=allrows(False)
    labels={r['sample_id']:r for r in read_jsonl(OLD/'labels2d.jsonl') if r['split'] in ['train','val']}
    training=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='val']
    if not training or not validation:raise RuntimeError('empty train/val')
    td,vd=Dataset(training,strategy,labels),Dataset(validation,strategy,labels)
    init=torch.load(directory/'initial_state.pt',map_location='cpu',weights_only=True)
    model=RayMarchingDecoder(**init['model_arguments']).cuda();model.load_state_dict(init['state_dict'])
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['learning_rate'])
    start=time.time();best=float('inf');bad=0;history=[];first=1
    if (dest/'last.pt').exists():
        c=torch.load(dest/'last.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(c['state_dict']);optimizer.load_state_dict(c['optimizer'])
        best,bad,history,first=c['best'],c['bad'],c['history'],c['epoch']+1
    for epoch in range(first,101):
        order=np.random.default_rng(42+epoch).permutation(len(training));td.set_epoch(epoch,True);vd.set_epoch(0,False)
        tr=run_epoch(model,td,order,'cuda',cfg,optimizer)
        with torch.no_grad():va=run_epoch(model,vd,np.arange(len(validation)),'cuda',cfg)
        entry=dict(epoch=epoch,train=tr,val=va,order_sha256=hashlib.sha256('\n'.join(training[i]['sample_id'] for i in order).encode()).hexdigest(),seconds=time.time()-start)
        history.append(entry);print(json.dumps(entry),flush=True)
        info=dict(state_dict=model.state_dict(),model_arguments=init['model_arguments'],strategy=strategy,
            source='GT2D',epoch=epoch,val_loss=va['loss'],config=cfg,
            initial_sha256=file_hash(directory/'initial_state.pt'),manifest_sha256=file_hash(directory/'manifest.jsonl'))
        if va['loss']<best:
            best,bad=va['loss'],0;torch.save(info,dest/'best.pt.tmp');(dest/'best.pt.tmp').replace(dest/'best.pt')
        else:bad+=1
        state=dict(info,optimizer=optimizer.state_dict(),best=best,bad=bad,history=history)
        torch.save(state,dest/'last.pt.tmp');(dest/'last.pt.tmp').replace(dest/'last.pt')
        atomic_json(dest/'history.json',history);atomic_json(dest/'run.json',dict(status='training',strategy=strategy,source='GT2D',epoch=epoch,best_validation_loss=best,seconds=time.time()-start,train_samples=len(training),val_samples=len(validation)))
        if bad>=10:break
    result=json.loads((dest/'run.json').read_text());result['status']='complete';atomic_json(dest/'run.json',result)
def evaluate():
    directory=path(False);dest=directory/'evaluation';dest.mkdir(parents=True,exist_ok=True)
    rows=[r for r in allrows(False) if r['split']=='test']
    gt2={r['sample_id']:r for r in read_jsonl(OLD/'labels2d.jsonl') if r['split']=='test'}
    gt3={r['sample_id']:r for r in read_jsonl(OLD/'evaluation_only.jsonl')}
    predictions={};checkpoints={}
    for strategy in STRATEGIES:
        c=torch.load(directory/strategy/'best.pt',map_location='cpu',weights_only=True);checkpoints[strategy]={k:c[k] for k in ['epoch','val_loss','initial_sha256','manifest_sha256']}
        model=RayMarchingDecoder(**c['model_arguments']).cuda();model.load_state_dict(c['state_dict']);model.eval()
        ds=Dataset(rows,strategy);predictions[strategy]=[]
        with torch.no_grad():
            for offset in range(0,len(rows),8):
                indices=list(range(offset,min(offset+8,len(rows))));inp,_,ids=ds.batch(indices,'cuda');result=model(inp)
                if not torch.isfinite(result['gaze_xyz_m']).all():raise RuntimeError('nonfinite evaluation')
                for b,j in enumerate(indices):
                    r=rows[j];sid=r['sample_id'];target=valid_point(gt3.get(sid,{}).get('target_3d',{}));eye=valid_point(gt3.get(sid,{}).get('eye_3d',{}))
                    xyz=result['gaze_xyz_m'][b].cpu().numpy();uv=result['reprojected_uv'][b].cpu().numpy();prob=result['inout_probability'][b].cpu().numpy()
                    angle=None
                    if target is not None and eye is not None:
                        va,vb=xyz-eye,target-eye
                        if min(np.linalg.norm(va),np.linalg.norm(vb))>1e-10:angle=float(np.rad2deg(np.arccos(np.clip(va@vb/np.linalg.norm(va)/np.linalg.norm(vb),-1,1))))
                    views=[]
                    for i,v in enumerate(r['views']):
                        label=gt2[sid];valid=bool(label['location_valid'][i]);targetuv=label['uv'][i]
                        views.append(dict(camera=v['camera'],predicted_uv=uv[i].tolist(),gt_uv=targetuv if valid else None,
                            distance_2d=float(np.linalg.norm(uv[i]-targetuv)) if valid else None,
                            inout_valid=bool(label['inout_valid'][i]),inout_gt=label['inout'][i],inout_probability=float(prob[i]),head_visible=v['head_bbox_xyxy'] is not None))
                    predictions[strategy].append(dict(sample_id=sid,scene=r['scene'],source=strategy,gaze_xyz=xyz.tolist(),
                        estimated_eye_xyz=arrays(r['cache_path'])['eye_xyz_m'].tolist(),target_gt_xyz=target.tolist() if target is not None else None,
                        distance_3d=float(np.linalg.norm(xyz-target)) if target is not None else None,angle_degrees=angle,views=views))
        (dest/('predictions_'+strategy+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in predictions[strategy]))
        del model,ds;torch.cuda.empty_cache()
    for k in ['initial_sha256','manifest_sha256']:
        if checkpoints['uniform'][k]!=checkpoints['surface_mixed'][k]:raise RuntimeError('unpaired '+k)
    metrics={s:metrics_for(predictions[s],'raw_calibration_unit') for s in STRATEGIES}
    differences=[b['distance_3d']-a['distance_3d'] for a,b in zip(predictions['uniform'],predictions['surface_mixed']) if a['distance_3d'] is not None and b['distance_3d'] is not None]
    if differences:
        rng=np.random.default_rng(42);delta=np.asarray(differences);boots=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(2000)]
        paired=dict(n=len(delta),mean_mixed_minus_uniform=float(delta.mean()),median_mixed_minus_uniform=float(np.median(delta)),
            sample_bootstrap95=np.percentile(boots,[2.5,97.5]).tolist(),note='sample bootstrap exploratory; correlated sequence frames, not independent-subject evidence')
    else:paired={}
    atomic_json(dest/'metrics.json',dict(metrics=metrics,paired_3d_difference=paired,checkpoints=checkpoints,GT_policy='GT2D training only; 3D/eye GT eval only',test_scene='Kitchen',units_verified=False))
    from .surface_visualize import render
    render(rows,predictions,dest)
    print('EVALUATION_COMPLETE',json.dumps(metrics),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','setup','coverage','smoke_train','train','evaluate'])
    p.add_argument('--scene',choices=SCENES);p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int)
    p.add_argument('--strategy',choices=STRATEGIES);a=p.parse_args()
    if a.stage=='prepare':prepare(a.scene,a.smoke,a.limit)
    elif a.stage=='setup':setup(a.smoke)
    elif a.stage=='coverage':coverage(a.smoke)
    elif a.stage=='smoke_train':smoke_train()
    elif a.stage=='train':train(a.strategy)
    else:evaluate()
if __name__=='__main__':main()
