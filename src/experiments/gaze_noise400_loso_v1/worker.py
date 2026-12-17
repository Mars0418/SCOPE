"""Eight independent fresh models; frozen baseline training loop and best3D selection."""
import os,sys,json,fcntl,copy,time,datetime,subprocess,xml.etree.ElementTree as ET
TASKS=[(f,s) for f in ['Commons','Kitchen','Lab','Shop'] for s in [42,43]]
if len(sys.argv)>1 and sys.argv[1]=='task':
    fold,seed=TASKS[int(os.environ['SLURM_PROCID'])];os.environ['MVGT_LOSO_FOLD']=fold
from pathlib import Path
import numpy as np
import torch
from cvgte.training import atomic_json,file_hash
from experiments.gaze_mixed400_best3d_v1 import run as baseline
from . import inputs as inp

def bind():
    baseline.inp=inp;baseline.OUT=inp.OUT;baseline.FOLDS=inp.FOLDS;baseline.VARIANTS=inp.VARIANTS
    baseline.Dataset=inp.Dataset;baseline.supervision_labels=inp.supervision_labels
    baseline.run_dir=lambda fold,variant,seed:inp.OUT/f'seed{seed}'/variant
    return baseline

def preflight(device='cuda'):
    r=bind();inp.verify(deep=True);r.selection.verify_cases();torch.set_num_threads(2)
    audit=inp.split_audit();aa=inp.audit_table()
    train=[x for x in inp.rows() if x['split']=='train' and aa[x['sample_id']]['usable']]
    labels=inp.supervision_labels(inp.FOLD,train)
    chosen=[]
    for scene in inp.FOLDS:
        if scene!=inp.FOLD:chosen.append(next(x for x in train if x['scene']==scene and labels[x['sample_id']]['common_localization']))
    chosen += [x for x in train if not labels[x['sample_id']]['common_localization']][:2]
    chosen += [x for x in train if x not in chosen][:8-len(chosen)]
    assert len(chosen)==8
    data=inp.Dataset(chosen,inp.FOLD,'C0400',labels);old=inp.parent.Dataset(chosen,inp.FOLD,'C0400',labels)
    x,y,ids=data.batch(range(8),device);x0,y0,ids0=old.batch(range(8),device)
    assert ids==ids0 and all(x['scene']!=inp.FOLD and x['split']=='train' for x in chosen)
    for k in x:
        if k not in ['query_xyz_m','query_mask']:torch.testing.assert_close(x[k],x0[k],rtol=0,atol=0,equal_nan=True)
    for k in y:torch.testing.assert_close(y[k],y0[k],rtol=0,atol=0,equal_nan=True)
    for row in chosen:
        sid=row['sample_id'];c=inp.fi.cached(inp.FOLD,sid);p=inp.parent.cached(inp.FOLD,sid)['points_400'];s=float(c['scene_scale_m'])
        assert np.array_equal(inp.perturb(p,s,sid,0),p)
        assert np.array_equal(inp.perturb(p,s,sid,inp.SIGMA),inp.cached(inp.FOLD,sid)['points'])
    q,good=r.targets(y,x);q0,_=r.targets(y0,x0)
    assert not torch.equal(q,q0) and torch.isfinite(q).all()
    torch.testing.assert_close(q[good].sum(-1),torch.ones(int(good.sum()),device=device))
    missing=dict(x,depth_m=torch.full_like(x['depth_m'],float('nan')),depth_valid=torch.zeros_like(x['depth_valid']))
    torch.testing.assert_close(q,r.targets(y,missing)[0],rtol=0,atol=0)
    reports=[]
    for seed in inp.SEEDS if device=='cuda' else [42]:
        model,_,_=r.build_model('C0400',seed);ih=r.w1.state_hash(model);model=model.to(device)
        with torch.no_grad():
            pred=model(x);before=float(r.loss(pred,y,x,1.)[0]);assert np.isfinite(before)
            neutral=model(missing);assert (neutral['occlusion_weight']==1).all()
            zero=dict(x,query_xyz_m=x0['query_xyz_m'],query_mask=x0['query_mask'])
            p0=model(zero);reference=model(x0)
            for k in ['probabilities','gaze_xyz_m','inout_probability','auxiliary_direction']:torch.testing.assert_close(p0[k],reference[k],rtol=0,atol=0)
            torch.testing.assert_close(r.loss(p0,y,zero,1.)[0],r.loss(reference,y0,x0,1.)[0],rtol=0,atol=0)
        if device=='cuda':
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
            def step():
                optimizer.zero_grad(set_to_none=True);value=r.loss(model(x),y,x,1.)[0];assert torch.isfinite(value)
                value.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());optimizer.step()
            for _ in range(8):step()
            with torch.no_grad():after=float(r.loss(model(x),y,x,1.)[0])
            assert after<before
            assert model.direction_head.weight.grad.abs().sum()>0 and model.blocks[0].q.weight.grad.abs().sum()>0
            state=copy.deepcopy(model.state_dict());opt=copy.deepcopy(optimizer.state_dict());step();expected=r.w1.state_hash(model)
            model.load_state_dict(state);optimizer.load_state_dict(opt);step();assert r.w1.state_hash(model)==expected
            measured=r.run_epoch(model,data,np.arange(8));assert np.isfinite(measured['distance_3d_cm'])
            del optimizer,state,opt
        else:after=None
        reports.append(dict(seed=seed,initial_state_sha256=ih,before=before,after=after,resume_exact=device=='cuda'))
        del model,pred,neutral,p0,reference
        if device=='cuda':torch.cuda.empty_cache()
    report=dict(status='passed',device=device,fold=inp.FOLD,protocol_sha256=file_hash(inp.OUT/'protocol.json'),
        zero_noise_matches_baseline=True,unchanged_nonpoint_inputs_and_labels=True,noise_exact_and_fixed=True,supervision_depth_independent=True,
        test_labels_in_training=0,split_audit=audit,samples=ids,results=reports)
    atomic_json(inp.OUT/('preflight.json' if device=='cuda' else 'cpu_check.json'),report)
    print('LOSO_PREFLIGHT_PASSED',inp.FOLD,device,json.dumps(reports),flush=True)

def allocation(d):
    raw=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
    physical={g.findtext('uuid').removeprefix('GPU-'):int(g.findtext('minor_number')) for g in ET.fromstring(raw).findall('gpu')}
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    record=dict(job_id=os.environ.get('SLURM_JOB_ID'),step_id=os.environ.get('SLURM_STEP_ID'),rank=int(os.environ['SLURM_PROCID']),
        fold=inp.FOLD,seed=seed,node=os.environ.get('SLURMD_NODENAME'),physical_gpu_minor=physical[uuid],device_uuid=uuid,
        job_gpu_indices=os.environ.get('SLURM_JOB_GPUS'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(d/'allocation.json',record);print('LOSO_WORKER_STARTED',json.dumps(record),flush=True)

def main():
    stage=sys.argv[1];torch.set_num_threads(2)
    if stage=='freeze':print(json.dumps(inp.freeze()['split_audit']),flush=True)
    elif stage=='prepare':inp.prepare();preflight('cpu')
    elif stage=='aggregate':
        from .report import aggregate
        aggregate()
    else:
        assert stage=='task'
        r=bind();d=r.run_dir(inp.FOLD,'C0400',seed);d.mkdir(parents=True,exist_ok=True);allocation(d)
        with (inp.OUT/'preflight.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (inp.OUT/'preflight.json').exists():preflight()
            p=json.loads((inp.OUT/'preflight.json').read_text());assert p['status']=='passed' and p['protocol_sha256']==file_hash(inp.OUT/'protocol.json')
        with (d/'task.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            r.train(inp.FOLD,'C0400',seed);r.evaluate(inp.FOLD,'C0400',seed)
if __name__=='__main__':main()
