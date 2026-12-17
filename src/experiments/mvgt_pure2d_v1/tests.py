"""Scientific invariants of the new supervision; no GPU or test labels needed."""
import torch
from experiments.mvgt_pure2d_v1.run import targets,loss,Dataset


def run():
    # Two different depths on one viewing ray have exactly the same 2D score.
    x=dict(query_xyz_m=torch.tensor([[[0.,0.,2.],[0.,0.,4.],[.4,0.,2.],[0.,0.,0.]]]),
        query_mask=torch.tensor([[True,True,True,False]]),
        K=torch.eye(3)[None,None],RT=torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None],
        image_hw=torch.ones(1,1,2))
    y=dict(uv=torch.zeros(1,1,2),location_valid=torch.ones(1,1,dtype=torch.bool),
        common_localization=torch.ones(1,dtype=torch.bool),paired_localization=torch.ones(1,dtype=torch.bool),
        inout=torch.ones(1,1),inout_valid=torch.ones(1,1,dtype=torch.bool))
    q,good=targets(y,x)
    expected=torch.softmax(torch.tensor([0.,0.,-4.]),0)
    torch.testing.assert_close(q[0,:3],expected)
    assert good.all() and q[0,0]==q[0,1] and q[0,2]<q[0,0] and q[0,3]==0 and not q.requires_grad
    # Neither sensed depth nor numerical GT 3D coordinates can affect q.
    changed=dict(x,depth_m=torch.tensor(float('nan')),depth_valid=torch.tensor(False),scene_scale_m=torch.tensor(-1.))
    torch.testing.assert_close(q,targets(dict(y,target_xyz=torch.full((1,3),float('nan'))),changed)[0],rtol=0,atol=0)
    # In/out-only supervision contributes gradients only through BCE.
    missing=dict(y,location_valid=torch.zeros_like(y['location_valid']),paired_localization=torch.zeros(1,dtype=torch.bool))
    qm,gm=targets(missing,x);assert not gm.any() and (qm==0).all()
    logits=torch.zeros(1,4,requires_grad=True);binary=torch.zeros(1,1,requires_grad=True)
    p=dict(log_probabilities=logits.log_softmax(-1),inout_probability=binary.sigmoid())
    value,detail=loss(p,missing,x);value.backward()
    assert torch.isfinite(value) and (logits.grad==0).all() and (binary.grad!=0).all()
    assert detail['spatial_samples']==0 and detail['inout_views']==1
    # Empty pool never gains probability mass on padding.
    empty=dict(x,query_mask=torch.zeros_like(x['query_mask']))
    qe,ge=targets(dict(y,paired_localization=torch.zeros(1,dtype=torch.bool)),empty)
    assert (qe==0).all() and not ge.any()
    # A second view with a different error ranking is normalized independently.
    xx={k:v.clone() for k,v in x.items()}
    for k in ['K','RT','image_hw']:xx[k]=xx[k].expand(-1,2,*([-1]*(xx[k].ndim-2))).clone()
    yy=dict(y,uv=torch.tensor([[[0.,0.],[.2,0.]]]),location_valid=torch.ones(1,2,dtype=torch.bool))
    qv,_=targets(yy,xx)
    torch.testing.assert_close(qv[0,:3],(expected+torch.softmax(torch.tensor([-4.,-4.,0.]),0))/2)
    try:Dataset([dict(sample_id='test',split='test')],'Commons','F09',dict(test=dict(split='test')))
    except AssertionError:pass
    else:raise AssertionError('Test labels accepted by training loader')
    print('PURE2D_INVARIANTS_PASSED',flush=True)


if __name__=='__main__':run()
