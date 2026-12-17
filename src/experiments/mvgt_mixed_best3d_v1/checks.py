"""Scientific and selection regression checks before the 24 training runs."""
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from cvgte import factorial_train as ft, w_series as w1
from cvgte.training import atomic_json, file_hash
from experiments.mvgt_pure2d_v1.tests import run as pure_tests
from . import inputs as inp
from .run import selection_step, save_checkpoint


def selection_tests():
    best3d, bestloss, bad, a, b = selection_step(math.inf, math.inf, 0,
        dict(distance_3d_cm=60., loss=10.))
    assert (best3d,bestloss,bad,a,b) == (60.,10.,0,True,True)
    # Improving loss must not reset 3D early stopping or replace best-3D.
    state = selection_step(best3d,bestloss,bad,dict(distance_3d_cm=61.,loss=9.))
    assert state == (60.,9.,1,False,True)
    # A worse loss must not block a genuinely better 3D checkpoint.
    state = selection_step(*state[:3],dict(distance_3d_cm=55.,loss=12.))
    assert state == (55.,9.,0,True,False)
    # Ties retain the earliest checkpoint; patience depends only on 3D.
    for _ in range(10):
        state = selection_step(*state[:3],dict(distance_3d_cm=55.,loss=8.))
    assert state[2] == 10 and state[3] is False
    for key in ['distance_3d_cm','loss']:
        v=dict(distance_3d_cm=55.,loss=8.);v[key]=float('nan')
        try: selection_step(*state[:3],v)
        except ValueError: pass
        else: raise AssertionError('Nonfinite selector value accepted')
    try:
        inp.Dataset([dict(sample_id='x',split='test')],inp.FOLD,'F09',{'x':dict(split='test')})
    except AssertionError: pass
    else: raise AssertionError('Test labels accepted in a training dataset')


def preflight():
    inp.verify()
    selection_tests()
    pure_tests()
    rows=inp.rows()
    split_ids={s:{r['sample_id'] for r in rows if r['split']==s} for s in ['train','val','test']}
    assert [len(split_ids[s]) for s in split_ids] == [1720,215,215]
    assert not (split_ids['train']&split_ids['val'] or split_ids['train']&split_ids['test'] or split_ids['val']&split_ids['test'])
    tr=[r for r in rows if r['split']=='train']; labels=inp.supervision_labels(inp.FOLD,tr)
    audit=inp.audit_table()
    eligible=[r for r in tr if audit[r['sample_id']]['ray_usable'] and audit[r['sample_id']]['wse_usable'] and labels[r['sample_id']]['common_localization']]
    selected=[next(r for r in eligible if r['scene']==s) for s in inp.fi.FOLDS]
    # Include in/out-only labels to exercise the original eligibility behavior.
    other=next((r for r in tr if audit[r['sample_id']]['ray_usable'] and audit[r['sample_id']]['wse_usable'] and not labels[r['sample_id']]['common_localization']),None)
    if other: selected.append(other)
    selected += [r for r in eligible if r not in selected][:8-len(selected)]
    report=[]; initial={}
    for variant,spec in inp.VARIANTS.items():
        equivalent=inp.pure.PARENTS.get(variant,variant)
        data=inp.Dataset(selected,inp.FOLD,variant,labels)
        x,y,ids=data.batch(range(8),'cuda')
        ref=inp.parent.Dataset(selected,inp.FOLD,equivalent,labels)
        xr,yr,_=ref.batch(range(8),'cuda')
        assert x.keys()==xr.keys()
        for k in x: torch.testing.assert_close(x[k],xr[k],rtol=0,atol=0,equal_nan=True)
        q,good=inp.targets(y,x,spec['supervision'])
        _,parent_good=ft.targets(yr,xr,'3d')
        assert torch.equal(good,parent_good)
        if spec['supervision']=='pure_gt2d':
            expected=inp.pure.targets(y,x)[0]
            changed=dict(x,depth_m=torch.tensor(float('nan'),device='cuda'),scene_scale_m=x['scene_scale_m']*999)
            torch.testing.assert_close(q,inp.pure.targets(dict(y,target_xyz=y['target_xyz']+999),changed)[0],rtol=0,atol=0)
        else:
            expected=ft.targets(yr,xr,spec['supervision'])[0]
        torch.testing.assert_close(q,expected,rtol=0,atol=0)
        del xr,yr
        for seed in inp.SEEDS:
            model,_,_=ft.build_model(spec['scorer'],seed)
            digest=w1.state_hash(model)
            previous=json.loads((ft.run_dir('Commons',equivalent,seed)/'config.json').read_text())
            assert digest==previous['initial_state_sha256']
            initial[f'{spec["scorer"]}:{seed}']=digest
        model,_,_=ft.build_model(spec['scorer'],42)
        model=model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        with torch.no_grad():
            p=model(x);before=float(inp.loss(p,y,x,spec['supervision'])[0])
            assert (p['probabilities'][~x['query_mask']]==0).all()
            torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(8,device='cuda'))
            torch.testing.assert_close(inp.loss(p,y,x,spec['supervision'])[1]['kl'],
                F.kl_div(p['log_probabilities'][good],q[good],reduction='batchmean'),rtol=2e-5,atol=1e-6)
        del p
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            value,_=inp.loss(model(x),y,x,spec['supervision']);value.backward()
            assert torch.isfinite(value)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
        with torch.no_grad():after=float(inp.loss(model(x),y,x,spec['supervision'])[0])
        assert after<before,(variant,before,after)
        if variant in ['F01','F12']:
            # Restoring both model and optimizer must reproduce the next update.
            path=inp.OUT/'preflight_resume.pt'
            save_checkpoint(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict()),path)
            optimizer.zero_grad(set_to_none=True)
            inp.loss(model(x),y,x,spec['supervision'])[0].backward();optimizer.step()
            expected_hash=w1.state_hash(model)
            ck=torch.load(path,map_location='cpu',weights_only=True)
            model.load_state_dict(ck['state_dict']);optimizer.load_state_dict(ck['optimizer'])
            optimizer.zero_grad(set_to_none=True)
            inp.loss(model(x),y,x,spec['supervision'])[0].backward();optimizer.step()
            assert w1.state_hash(model)==expected_hash
            path.unlink();del ck
        report.append(dict(variant=variant,samples=ids,loss_before=before,loss_after=after,
            original_inputs_exact=True,original_objective_exact=True,paired_localization_exact=True,
            supervised_samples=int(good.sum())))
        print('BEST3D_PREFLIGHT',variant,before,after,flush=True)
        del model,optimizer,x,y,q
        torch.cuda.empty_cache()
    atomic_json(inp.OUT/'preflight.json',dict(status='passed',results=report,initial_states=initial,
        selection_tests=True,test_labels_excluded=True,resume_next_update_exact=True,
        protocol_sha256=file_hash(inp.OUT/'protocol.json')))
