"""Real-input checks: five-view padding, unchanged scorer/loss, metric units and resume."""
import argparse,io,time
import numpy as np
import torch
from .base import *
from . import inputs as inp
from .protocol import verify_training
from .run import build_model,loss,epoch
from experiments.gaze_mixed400_best3d_v1 import selection

def check_batch(data,indices,device):
    x,y,sids=data.batch(indices,device)
    model,arguments,_=build_model('C0400',42);model=model.to(device).eval()
    with torch.no_grad():
        pred=model(x)
        assert torch.isfinite(pred['gaze_xyz_m']).all() and torch.isfinite(pred['probabilities']).all()
        torch.testing.assert_close(pred['probabilities'].sum(-1),torch.ones(len(indices),device=device))
        assert (pred['probabilities'][~x['query_mask']]==0).all()
        # Padded cameras must remain invisible even if their visual tensor is arbitrary.
        absent=~y['inout_valid'].bool();xx=dict(x);xx['semantic']=x['semantic'].clone();xx['semantic'][absent]=7.
        alternate=model(xx)
        torch.testing.assert_close(alternate['gaze_xyz_m'],pred['gaze_xyz_m'],rtol=1e-6,atol=1e-6)
        # Labels are never part of forward inputs; changing targets changes loss, not predictions.
        yy={k:v.clone() for k,v in y.items()};yy['target_xyz']+=x['scene_scale_m'][:,None]*.2
        v0,_=loss(pred,y,x,1.);v1,_=loss(pred,yy,x,1.)
        assert torch.isfinite(v0) and torch.isfinite(v1) and abs(float(v0-v1))>1e-6
    opt=torch.optim.Adam(model.parameters(),lr=1e-4);model.train();opt.zero_grad(set_to_none=True)
    pred=model(x);value,_=loss(pred,y,x,1.);value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)>0
    opt.step();model.eval()
    with torch.no_grad():reference=model(x)['gaze_xyz_m'].detach()
    buffer=io.BytesIO();torch.save(dict(state_dict=model.state_dict(),optimizer=opt.state_dict()),buffer);buffer.seek(0)
    loaded=torch.load(buffer,map_location=device,weights_only=True)
    restored,_,_=build_model('C0400',43);restored=restored.to(device).eval();restored.load_state_dict(loaded['state_dict'])
    opt2=torch.optim.Adam(restored.parameters(),lr=1e-4);opt2.load_state_dict(loaded['optimizer'])
    with torch.no_grad():torch.testing.assert_close(restored(x)['gaze_xyz_m'],reference,rtol=0,atol=0)
    # Check earliest-tie and patience decisions using deliberately opposed loss and distance histories.
    best=float('inf');bad=0;selected=None
    for i,(d,l) in enumerate([(12.,9.),(9.,8.),(9.,7.),(11.,6.)],1):
        decision=selection.advance(dict(distance_3d_cm=d,loss=l,localization_metric_samples=2),best,bad)
        best,bad=decision['best'],decision['bad']
        if decision['improved']:selected=i
    assert selected==2 and best==9. and bad==2
    assert np.isclose(float(np.linalg.norm(np.array([.03,.04,0]))*100),5.)
    return dict(samples=sids,device=device,loss_before_step=float(value.detach()),arguments=arguments,
        padded_views_ignored=True,finite_gradients=True,checkpoint_and_optimizer_restore=True,
        label_input_separation=True,selection_by_3d_earliest_tie=True,units_3cm_4cm_equals_5cm=True)

def pilot(device='cpu'):
    ready=[r for r in rows(OUT/'pilot/audit_000.jsonl') if r['status']=='ready']
    chosen=[ready[0],next(r for r in ready if len(r['present_cameras'])==5)]
    allrows={r['sample_id']:r for r in inp.manifest()};rs=[allrows[r['sample_id']] for r in chosen]
    # A diagnostic-only temporary calibration: never written to formal r0/candidate caches.
    inp.policy=lambda:dict(folds=['mixed'],noise_sigma_fraction=.0025)
    norm=[n for r in ready for n in r['raw_norms']];r0={'mixed':dict(r0=float(np.median(norm)))}
    prepared={}
    for row in rs:
        with np.load(raw_dir(row)/'geometry.npz') as z:a={k:z[k] for k in z.files}
        c,counts=inp.conditions_one(row,r0,a);assert counts[0]['supported']>0
        a['semantic']=np.load(raw_dir(row)/'semantic.npy');prepared[row['sample_id']]=(a,c)
    inp.load_sample=lambda sid,recording:prepared[sid]
    result=check_batch(inp.Dataset(rs,'mixed'),[0,1],device)
    save(OUT/'pilot/training_check.json',dict(status='passed',diagnostic_only=True,**result,checked_utc=now()))
    print('PILOT_TRAINING_CHECK',json.dumps(result),flush=True)

def formal():
    p=verify_training();assert read(OUT/'prepared.json')['status']=='complete'
    allrows=inp.assigned('mixed');train=[r for r in allrows if r['split']=='train'];data=inp.Dataset(train,'mixed')
    ids=data.usable_indices();assert len(ids)>=2
    # Prefer one three-view and one five-view example to exercise both paths together.
    pick=[int(ids[0])]
    other=next((int(i) for i in ids if len(train[int(i)]['rgb_entries'])!=len(train[pick[0]]['rgb_entries'])),int(ids[1]))
    pick.append(other);result=check_batch(data,pick,'cuda')
    counts=read(OUT/'prepared.json')['counts'];raw={r['sample_id']:r for r in rows(OUT/'raw_audit.jsonl')};r0=read(OUT/'r0.json')
    for fold in p['policy']['folds']:
        assert all(counts[fold][s]['usable']>0 for s in ['train','val','test'])
        d=inp.Dataset([r for r in inp.assigned(fold) if r['split']=='train'],fold)
        i=d.usable_indices()[0];x,y,_=d.batch([i],'cuda')
        assert x['query_mask'].any() and torch.isfinite(x['direction_world']).all()
        assert not {'target_xyz','target_master_m','recorded_surface_gap_m'}&set(x)
        norms=[n for row,s in zip(inp.manifest(),inp.splits()['assignment'][fold])
               if s=='train' and raw[row['sample_id']]['status']=='ready' for n in raw[row['sample_id']]['raw_norms']]
        assert r0[fold]['r0']==float(np.median(norms)) and r0[fold]['training_views']==len(norms)
    save(OUT/'preflight.json',dict(status='passed',protocol_sha256=digest(OUT/'protocol.json'),
        prepared_sha256=digest(OUT/'prepared.json'),checks=result,folds=p['policy']['folds'],allocation=allocation(),checked_utc=now()))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['pilot','formal']);parser.add_argument('--device',default='cpu')
    a=parser.parse_args();torch.set_num_threads(2)
    if a.stage=='pilot':pilot(a.device)
    else:formal()
if __name__=='__main__':main()
