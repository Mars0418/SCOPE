import json
import numpy as np
import torch
from torch.nn import functional as F
from .common import OUT,VARIANTS,rows,cache_path,atomic,digest
from .protocol import verify
from .data import Dataset,queries,geometry
from .model import Decoder,targets,loss
from .run import seed_all,state_hash,save

def preflight(teacher):
    verify();allrows=rows();assert len({r['sample_id'] for r in allrows})==2150
    assert all(cache_path(r).exists() for r in allrows),'missing_geometry'
    variants=[v for v,spec in VARIANTS.items() if spec['teacher']==teacher]
    ds=Dataset('train',variants[0]);selected=[]
    for scene in ['Commons','Kitchen','Lab','Shop']:
        selected.extend([i for i,r in enumerate(ds.rows) if r['scene']==scene][:2])
    x,y,ids=ds.batch(selected)
    assert x['query_xyz_m'].shape==(8,1200,3) and x['semantic'].shape==(8,6,1024,32,32)
    assert set(x)=={'K','RT','image_hw','scene_scale_m','depth_m','semantic','query_xyz_m'}
    for r in [ds.rows[i] for i in selected]:
        a=geometry(str(cache_path(r)))
        assert .1<float(a['scene_scale_m'])<100
        q0=queries(a,r['sample_id'],42,1,True);q1=queries(a,r['sample_id'],42,2,True)
        assert not np.array_equal(q0,q1)
        np.testing.assert_array_equal(q0,queries(a,r['sample_id'],42,1,True))
    results=[];hashes={}
    for seed in [42,43]:seed_all(seed);hashes[seed]=state_hash(Decoder())
    assert hashes[42]!=hashes[43]
    for variant in variants:
        mode=VARIANTS[variant]['supervision'];seed_all(42);m=Decoder();assert state_hash(m)==hashes[42];m=m.cuda()
        opt=torch.optim.Adam(m.parameters(),lr=1e-4)
        p=m(x);q,good=targets(p,x,y,mode);before=float(loss(p,x,y,mode)[0])
        torch.testing.assert_close(p['probabilities'].sum(-1),torch.ones(8,device='cuda'))
        torch.testing.assert_close(torch.tensor(loss(p,x,y,mode)[1]['kl'],device='cuda'),F.kl_div(p['log_probabilities'][good],q[good],reduction='batchmean'),atol=1e-5,rtol=1e-5)
        if mode=='pseudo':
            altered=dict(y,target_xyz=y['target_xyz']+999,target_valid=~y['target_valid'].bool(),uv=y['uv']+999,
                         location_valid=~y['location_valid'].bool(),inout=1-y['inout'])
            torch.testing.assert_close(loss(p,x,y,mode)[0],loss(p,x,altered,mode)[0],rtol=0,atol=0)
        else:
            altered=dict(p,delta=torch.full_like(p['delta'],999),uv=p['uv']+999)
            torch.testing.assert_close(q,targets(altered,dict(x,depth_m=x['depth_m']*999),y,mode)[0],rtol=0,atol=0)
        del p,q
        for _ in range(12):
            opt.zero_grad(set_to_none=True);value,_=loss(m(x),x,y,mode);value.backward()
            assert torch.isfinite(value) and all(a.grad is None or torch.isfinite(a.grad).all() for a in m.parameters())
            opt.step()
        after=float(loss(m(x),x,y,mode)[0]);assert after<before,(variant,before,after)
        path=OUT/f'check_resume_{teacher}.pt';save(path,dict(model=m.state_dict(),optimizer=opt.state_dict()))
        opt.zero_grad();loss(m(x),x,y,mode)[0].backward();opt.step();expected=state_hash(m)
        ck=torch.load(path,weights_only=True);m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        opt.zero_grad();loss(m(x),x,y,mode)[0].backward();opt.step();assert state_hash(m)==expected
        path.unlink();del ck
        results.append(dict(variant=variant,loss_before=before,loss_after=after,initial_sha256=hashes[42],resume_exact=True))
        print('PREFLIGHT',json.dumps(results[-1]),flush=True)
        del m,opt;torch.cuda.empty_cache()
    try:Dataset('test',variants[0])
    except AssertionError:pass
    else:raise AssertionError('training_can_read_test_labels')
    atomic(OUT/f'preflight_{teacher}.json',dict(status='passed',protocol_sha256=digest(OUT/'protocol.json'),results=results,
        samples=ids,test_labels_prohibited=True,pseudo_loss_gt_independent=True,gt3d_target_depth_independent=True))
