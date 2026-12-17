"""Early real batch check while the full audit/GPU acceptance are queued."""
import hashlib
import torch
from experiments.mvgt_pure2d_v1 import run as r


def main():
    torch.set_num_threads(2)
    r.verify(require_audit=False)
    fold='Commons';rows=[x for x in r.ds.rows_for(fold) if x['split']=='train']
    labels=r.supervision_labels(fold,rows);audit=r.fi.audit_table(fold)
    usable=[x for x in rows if audit[x['sample_id']]['ray_usable'] and audit[x['sample_id']]['wse_usable']]
    chosen=[x for x in usable if not labels[x['sample_id']]['common_localization']][:2]
    chosen += [x for x in usable if labels[x['sample_id']]['common_localization']][:8-len(chosen)]
    reports=[];hashes={}
    for variant,spec in r.VARIANTS.items():
        x,y,ids=r.ft.Dataset(chosen,fold,r.PARENTS[variant],labels).batch(range(8),'cpu')
        _,old_good=r.ft.targets(y,x,'3d');y['paired_localization']=old_good
        q,good=r.targets(y,x);assert torch.equal(old_good,good)
        digest=hashlib.sha256(q.numpy().tobytes()).hexdigest()
        if spec['sampler'] in hashes:assert hashes[spec['sampler']]==digest
        hashes[spec['sampler']]=digest
        changed=dict(x,depth_m=torch.tensor(float('nan')),depth_valid=torch.tensor(False))
        torch.testing.assert_close(q,r.targets(y,changed)[0],rtol=0,atol=0)
        model,_,_=r.build_model(spec['scorer'],42)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        with torch.no_grad():before=float(r.loss(model(x),y,x)[0])
        for _ in range(5):
            optimizer.zero_grad(set_to_none=True);value,_=r.loss(model(x),y,x)
            assert torch.isfinite(value);value.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
        with torch.no_grad():after=float(r.loss(model(x),y,x)[0])
        assert after<before,(variant,before,after)
        reports.append(dict(variant=variant,before=before,after=after,samples=ids,spatial_samples=int(good.sum())))
        print('PURE2D_REAL_CPU',variant,before,after,flush=True)
        del x,y,q,changed,model,optimizer
    r.atomic_json(r.OUT/'early_real_check.json',dict(status='passed',device='cpu',batch_size=8,
        results=reports,protocol_sha256=r.file_hash(r.OUT/'protocol.json'),
        note='Four real batches, five steps each; full audit and GPU preflight remain required.'))


if __name__=='__main__':main()
