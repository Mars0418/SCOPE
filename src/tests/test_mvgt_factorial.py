"""Invariant tests for the scientific contrast, not implementation snapshots."""
import numpy as np
import torch

from cvgte import factorial_inputs as fi
from cvgte.factorial_train import targets, loss, supervision_labels
from cvgte.model_surface_masked import SurfaceDecoder
from cvgte.model_w7_person_view import PersonViewScorer


def run():
    # Equal solid angle and rotation-independent radial/angular bounds.
    omega = 2*np.pi*(1-np.cos(np.deg2rad(fi.HALF_ANGLE)))
    np.testing.assert_allclose(omega,4*np.arcsin(np.sin(np.deg2rad(12))**2),rtol=1e-12)
    eye=np.array([13.,-8.,21.])
    for direction in [np.array([0.,0.,1.]),np.array([0.,1.,0.]),np.array([1.,2.,3.])]:
        rays=fi.round_rays(direction)
        assert rays.shape==(25,3)
        np.testing.assert_allclose(np.linalg.norm(rays,axis=1),1,atol=1e-7)
        assert fi.round_inside(eye+3*rays,eye,direction,[2.,4.]).all()
        assert not fi.round_inside(eye-3*rays,eye,direction,[2.,4.]).any()
        assert not fi.round_inside(eye+5*rays,eye,direction,[2.,4.]).any()
    # A corner accepted by the old square is outside the equal-area round cone.
    v=np.array([[np.tan(np.deg2rad(12)),np.tan(np.deg2rad(12)),1.]])
    assert not fi.round_inside(v,np.zeros(3),np.array([0.,0.,1.]),[0.,2.]).any()

    B,V,N=3,6,5
    mask=torch.tensor([[1,1,0,0,0],[1,0,1,0,0],[1,1,1,1,0]],dtype=torch.bool)
    valid=mask[:,None,:].expand(-1,V,-1).clone()
    labels=dict(common_localization=torch.tensor([1,0,1],dtype=torch.bool),
        target_valid=torch.tensor([1,0,1],dtype=torch.bool),target_xyz=torch.tensor([[1.,0.,0.],[0.,0.,0.],[1e9,1e9,1e9]]),
        legacy_uv=torch.zeros(B,V,N,2),legacy_delta=torch.zeros(B,V,N),legacy_valid=valid,
        uv=torch.zeros(B,V,2),location_valid=torch.ones(B,V,dtype=torch.bool),
        inout=torch.ones(B,V),inout_valid=torch.ones(B,V,dtype=torch.bool))
    cache=dict(query_mask=mask,query_xyz_m=torch.randn(B,N,3),scene_scale_m=torch.ones(B))
    for method in ['2d','3d']:
        q,good=targets(labels,cache,method)
        assert good.tolist()==[True,False,True]
        assert torch.isfinite(q).all() and not q.requires_grad
        assert (q[~mask]==0).all() and (q[1]==0).all()
        torch.testing.assert_close(q.sum(-1),torch.tensor([1.,0.,1.]))
        score=torch.zeros(B,N,requires_grad=True)
        inout_logits=torch.zeros(B,V,requires_grad=True)
        pred=dict(log_probabilities=torch.log_softmax(score.masked_fill(~mask,-1e8),-1),
                  inout_probability=inout_logits.sigmoid())
        value,detail=loss(pred,labels,cache,method);value.backward()
        assert torch.isfinite(value) and torch.isfinite(score.grad).all()
        assert (score.grad[1]==0).all() and (inout_logits.grad[1]!=0).all()
        assert detail['spatial_samples']==2 and detail['inout_views']==18
    # Common-label sample with no realizable 2D support: BCE only in both arms.
    missing=dict(labels,legacy_valid=torch.zeros_like(valid))
    for method in ['2d','3d']:
        q,good=targets(missing,cache,method)
        assert not good.any() and (q==0).all()
    # Empty candidate pools must never become a uniform prediction over padding.
    for model in [SurfaceDecoder(semantic_dim=4),PersonViewScorer(semantic_dim=4)]:
        try:model(dict(query_xyz_m=torch.zeros(1,2,3),query_mask=torch.zeros(1,2,dtype=torch.bool)))
        except ValueError:pass
        else:raise AssertionError('Empty input accepted by scorer')
    try:supervision_labels('Commons',[dict(sample_id='test',split='test')])
    except AssertionError:pass
    else:raise AssertionError('Test labels accepted in train loader')
    # Native WSE must select unchanged, distinct source points; short/empty stay so.
    rng=np.random.default_rng(42)
    cloud=np.column_stack([rng.uniform(-.1,.1,1700),rng.uniform(-.1,.1,1700),np.ones(1700)*2]).astype(np.float32)
    points,ids,_=fi.sw.select_surface(cloud,np.zeros(3),np.array([0,0,1.]),fi.HALF_ANGLE,[1.,3.],3.,'invariant')
    assert len(points)==1200 and len(np.unique(ids))==1200 and np.array_equal(points,cloud[ids])
    for n in [0,3]:
        points,ids,_=fi.sw.select_surface(cloud[:n],np.zeros(3),np.array([0,0,1.]),fi.HALF_ANGLE,[1.,3.],3.,'short')
        assert len(points)==n and np.array_equal(points,cloud[:n][ids])
    print('FACTORIAL_INVARIANT_TESTS_PASSED',flush=True)


if __name__=='__main__':run()
