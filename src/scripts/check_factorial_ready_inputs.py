"""Early CPU check using already prepared training inputs; no held-out labels."""
import hashlib
import json
import numpy as np
import torch
from cvgte import factorial_inputs as fi, factorial_train as ft
from cvgte.training import atomic_json, read_jsonl


def main():
    torch.set_num_threads(4)
    fold='Kitchen'
    rows=[r for r in ft.ds.rows_for(fold) if r['split']=='train' and fi.cache_path(fold,r['sample_id']).exists()]
    label2=ft.ds.train_labels();allowed={r['sample_id'] for r in rows}
    label3={r['sample_id']:ft.ds.valid_point(r.get('target_3d',{}))
            for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl') if r['sample_id'] in allowed}
    ready=[];labels={}
    for row in rows:
        sid=row['sample_id'];c=fi.cached(fold,sid)
        if not c['ray_mask'].any() or not c['wse_mask'].any():continue
        target=label3[sid];l=label2[sid]
        labels[sid]=dict(l,split='train',target_xyz=target.tolist() if target is not None else [0.,0.,0.],
            target_valid=target is not None,common_localization=target is not None and any(l['location_valid']))
        ready.append(row)
    assert len(ready)>=8
    ready.sort(key=lambda r:len(fi.cached(fold,r['sample_id'])['wse_points']))
    chosen=ready[:4]+ready[-4:]
    reports=[];target_hashes={}
    for variant,spec in fi.VARIANTS.items():
        data=ft.Dataset(chosen,fold,variant,labels)
        x,y,ids=data.batch(range(8),'cpu')
        q,good=ft.targets(y,x,spec['supervision'])
        digest=hashlib.sha256(q.numpy().tobytes()).hexdigest()
        key=(spec['supervision'],spec['sampler'])
        if key in target_hashes:assert target_hashes[key]==digest
        target_hashes[key]=digest
        model,_,_=ft.build_model(spec['scorer'],42)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        with torch.no_grad():
            p=model(x);before=float(ft.loss(p,y,x,spec['supervision'])[0])
            assert (p['probabilities'][~x['query_mask']]==0).all()
            torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(8))
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True);value,_=ft.loss(model(x),y,x,spec['supervision'])
            assert torch.isfinite(value);value.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
        with torch.no_grad():after=float(ft.loss(model(x),y,x,spec['supervision'])[0])
        assert after<before,(variant,before,after)
        reports.append(dict(variant=variant,before=before,after=after,samples=ids,
            supported_counts=x['query_mask'].sum(-1).tolist(),common_localization=int(good.sum())))
        print('REAL_CPU_CHECK',variant,before,after,flush=True)
    atomic_json(fi.OUT/'early_real_check.json',dict(status='passed',fold=fold,results=reports,
        note='Early CPU engineering check; full four-fold GPU preflight remains mandatory.'))


if __name__=='__main__':main()
