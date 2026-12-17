"""Reuse frozen baseline training functions, with isolated noise input/output binding."""
import os,sys,json,fcntl
TASKS=[('N025',42),('N025',43),('N050',42),('N050',43)]
if len(sys.argv)>1 and sys.argv[1]=='task':
    level,seed=TASKS[int(os.environ['SLURM_PROCID'])]
    os.environ['MVGT_NOISE_LEVEL']=level
from . import inputs as inp
from experiments.gaze_mixed400_best3d_v1 import run as baseline_run
from cvgte.training import atomic_json,file_hash

def bind():
    baseline_run.inp=inp
    baseline_run.OUT=inp.OUT
    baseline_run.Dataset=inp.Dataset
    return baseline_run

def check_paired_inputs():
    import numpy as np
    import torch
    r=baseline_run
    rows=[x for x in inp.rows() if x['split']=='train'][:8]
    labels=inp.supervision_labels(inp.FOLD,rows)
    old=inp.parent.Dataset(rows,inp.FOLD,'C0400',labels)
    new=inp.Dataset(rows,inp.FOLD,'C0400',labels)
    x,y,ids=old.batch(range(8),'cuda');xx,yy,ids2=new.batch(range(8),'cuda')
    assert ids==ids2 and x.keys()==xx.keys()
    for k in x:
        if k not in ['query_xyz_m','query_mask']:torch.testing.assert_close(x[k],xx[k],rtol=0,atol=0,equal_nan=True)
    for k in y:torch.testing.assert_close(y[k],yy[k],rtol=0,atol=0,equal_nan=True)
    for row in rows:
        c=inp.parent.cached(inp.FOLD,row['sample_id']);p=c['points'];s=float(c['scene_scale_m'])
        assert np.array_equal(inp.perturb(p,s,row['sample_id'],0),p)
        a=inp.perturb(p,s,row['sample_id'],.0025);b=inp.perturb(p,s,row['sample_id'],.005)
        np.testing.assert_allclose(b-p,2*(a-p),atol=2e-4,rtol=2e-4)
        assert np.array_equal(a,inp.perturb(p,s,row['sample_id'],.0025))
    q0,g0=r.targets(y,x);q1,g1=r.targets(yy,xx)
    assert not torch.equal(x['query_xyz_m'],xx['query_xyz_m'])
    assert not torch.equal(q0,q1)
    assert torch.isfinite(q1).all()
    atomic_json(inp.OUT/'paired_input_check.json',dict(status='passed',unchanged_nonpoint_inputs_and_labels=True,
        zero_noise_exact=True,fixed_noise_reproducible=True,paired_amplitudes=True,targets_recomputed=True,samples=ids))

def main():
    stage=sys.argv[1]
    if stage=='freeze':
        inp.freeze();inp.verify(prepared=False);print('FROZEN',inp.LEVEL,flush=True);return
    r=bind()
    if stage=='aggregate':r.aggregate();return
    assert stage=='task'
    import torch,datetime
    torch.set_num_threads(2)
    record=dict(level=level,seed=seed,job_id=os.environ.get('SLURM_JOB_ID'),step_id=os.environ.get('SLURM_STEP_ID'),
        rank=int(os.environ['SLURM_PROCID']),node=os.environ.get('SLURMD_NODENAME'),
        job_gpu_indices=os.environ.get('SLURM_JOB_GPUS'),step_gpu_indices=os.environ.get('SLURM_STEP_GPUS'),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    assert torch.cuda.is_available()
    # gpu-bind exposes one allocated device per worker; never select outside the allocation.
    assert torch.cuda.device_count()==1,torch.cuda.device_count()
    record['device_name']=torch.cuda.get_device_name(0)
    record['device_uuid']=str(getattr(torch.cuda.get_device_properties(0),'uuid','unavailable'))
    d=r.run_dir('mixed','C0400',seed);d.mkdir(parents=True,exist_ok=True)
    atomic_json(d/'allocation.json',record);print('NOISE_WORKER_STARTED',json.dumps(record),flush=True)
    with (inp.OUT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        inp.prepare()
        pre=inp.OUT/'preflight.json'
        if not pre.exists():
            check_paired_inputs()
            r.preflight()
        else:
            p=json.loads(pre.read_text());assert p['status']=='passed' and p['protocol_sha256']==file_hash(inp.OUT/'protocol.json')
    with (d/'task.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r.train('mixed','C0400',seed);r.evaluate('mixed','C0400',seed)
if __name__=='__main__':main()
