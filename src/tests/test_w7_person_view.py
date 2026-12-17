"""No-depth scorer contracts and shared two-seed experiment inputs."""
import copy
import numpy as np
import pytest
import torch
from cvgte.model_w7_person_view import PersonViewScorer
from cvgte.w6_supervision import distribution_loss
from cvgte.w7_inputs import local_frame
from cvgte import w6_surface_train as a, w6_seed43_train as b
from cvgte.w_series import state_hash
from cvgte.training import seed_everything

def fixture(device="cpu"):
    seed_everything(42)
    B,V,N,C=2,3,5,16
    p=torch.tensor([[-.4,0,3],[.2,.2,3],[0,-.3,4],[.4,0,4],[0,0,-2.]],dtype=torch.float32)[None].repeat(B,1,1)
    K=torch.tensor([[10.,0,8],[0,10,8],[0,0,1]])[None,None].repeat(B,V,1,1)
    RT=torch.eye(4)[:3][None,None].repeat(B,V,1,1);RT[:,1,0,3]=.5;RT[:,2,1,3]=.2
    cache=dict(query_xyz_m=p,query_mask=torch.ones(B,N,dtype=torch.bool),semantic=torch.randn(B,V,C,6,8),
       K=K,RT=RT,image_hw=torch.full((B,V,2),16.),scene_scale_m=torch.full((B,),10.),
       eye_xyz=torch.zeros(B,3),local_frame=torch.eye(3)[None].repeat(B,1,1),
       head_uv=torch.rand(B,V,9,2)*.3+.3,head_point_valid=torch.ones(B,V,9,dtype=torch.bool),
       head_valid=torch.ones(B,V,dtype=torch.bool),head_metadata=torch.randn(B,V,10))
    cache={k:v.to(device) for k,v in cache.items()}
    model=PersonViewScorer(semantic_dim=C,dimension=32,heads=4).to(device)
    labels=dict(target_xyz=p[:,0].to(device),target_valid=torch.ones(B,dtype=torch.bool,device=device),
        inout=torch.ones(B,V,device=device),inout_valid=torch.ones(B,V,dtype=torch.bool,device=device))
    return model,cache,labels

def test_shapes_normalization():
    m,c,_=fixture();p=m(c)
    torch.testing.assert_close(p["probabilities"].sum(-1),torch.ones(2))
    assert (p["probabilities"][:,-1]==0).all()
    torch.testing.assert_close(p["view_attention"].sum(1)[:,:-1],torch.ones(2,4))

def test_depth_fields_irrelevant():
    m,c,_=fixture();p=m(c)
    c.update(depth_m=torch.full((2,3,16,16),float("nan")),depth_valid=torch.zeros(2,3,16,16,dtype=torch.bool),
             delta=torch.ones(2,3,5)*1e5)
    q=m(c)
    torch.testing.assert_close(p["probabilities"],q["probabilities"],rtol=0,atol=0)

def test_view_permutation():
    m,c,_=fixture();p=m(c);order=[2,0,1]
    keys=["semantic","K","RT","image_hw","head_uv","head_point_valid","head_valid","head_metadata"]
    d={k:v[:,order] if k in keys else v for k,v in c.items()}
    q=m(d);torch.testing.assert_close(p["probabilities"],q["probabilities"],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(p["inout_probability"][:,order],q["inout_probability"],atol=1e-6,rtol=1e-5)

def test_candidate_permutation():
    m,c,_=fixture();p=m(c);order=[3,1,4,0,2]
    d=dict(c,query_xyz_m=c["query_xyz_m"][:,order],query_mask=c["query_mask"][:,order])
    q=m(d);torch.testing.assert_close(p["probabilities"][:,order],q["probabilities"],atol=1e-6,rtol=1e-5)

def test_padding_and_batch_single():
    m,c,_=fixture();c["query_mask"][0,2:]=False;p=m(c)
    d={k:v[:1] for k,v in c.items()};q=m(d)
    assert not p["probabilities"][0,2:].any()
    torch.testing.assert_close(p["gaze_xyz_m"][0],q["gaze_xyz_m"][0],atol=1e-5,rtol=1e-5)
    c["query_xyz_m"][0,2:]=9999.;r=m(c)
    torch.testing.assert_close(p["probabilities"][0],r["probabilities"][0],atol=1e-6,rtol=1e-5)

def test_no_heads():
    m,c,_=fixture();c["head_valid"][:]=False;c["head_point_valid"][:]=False;p=m(c)
    assert torch.isfinite(p["gaze_xyz_m"]).all() and not p["head_attention"].any()

def test_single_view():
    m,c,_=fixture()
    for k in ["semantic","K","RT","image_hw","head_uv","head_point_valid","head_valid","head_metadata"]:c[k]=c[k][:,:1]
    p=m(c);assert p["view_attention"].shape==(2,1,5)

def test_no_rgb_is_error():
    m,c,_=fixture();c["query_xyz_m"][:,:,2]=-5
    with pytest.raises(ValueError,match="RGB"):m(c)

def test_rigid_frame_equivariance():
    m,c,_=fixture();p=m(c)
    R=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    t=torch.tensor([5.,-9.,2.]);d={k:v.clone() for k,v in c.items()}
    d["query_xyz_m"]=c["query_xyz_m"]@R.T+t
    d["eye_xyz"]=c["eye_xyz"]@R.T+t
    d["local_frame"]=R[None]@c["local_frame"]
    d["RT"][...,:3]=c["RT"][...,:3]@R.T
    d["RT"][...,3]=c["RT"][...,3]-torch.einsum("bvij,j->bvi",d["RT"][...,:3],t)
    q=m(d)
    torch.testing.assert_close(p["probabilities"],q["probabilities"],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(p["gaze_xyz_m"]@R.T+t,q["gaze_xyz_m"],atol=1e-5,rtol=1e-5)

def test_scale_invariance():
    m,c,_=fixture();p=m(c);d={k:v.clone() for k,v in c.items()}
    for k in ["query_xyz_m","eye_xyz","scene_scale_m"]:d[k]*=.01
    d["RT"][...,3]*=.01
    q=m(d);torch.testing.assert_close(p["probabilities"],q["probabilities"],atol=1e-6,rtol=1e-5)

def test_gradient_cpu():
    m,c,l=fixture();loss,_=distribution_loss(m(c),l,c);loss.backward()
    assert torch.isfinite(loss)
    assert m.semantic_projection.weight.grad.abs().sum()>0
    assert m.q.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA requires Slurm GPU")
def test_deterministic_cuda_backward():
    m,c,l=fixture("cuda")
    loss,_=distribution_loss(m(c),l,c);loss.backward()
    first=m.semantic_projection.weight.grad.clone()
    m2,c2,l2=fixture("cuda");loss2,_=distribution_loss(m2(c2),l2,c2);loss2.backward()
    torch.testing.assert_close(first,m2.semantic_projection.weight.grad,atol=0,rtol=0)
    assert torch.isfinite(first).all()

def test_seed43_fresh_and_same_candidate_files():
    x,_,_=a.build_model();y,_,_=b.build_model();z,_,_=b.build_model()
    assert state_hash(x)!=state_hash(y) and state_hash(y)==state_hash(z)
    for fold in a.FOLDS:
        sid=a.ds.rows_for(fold)[0]["sample_id"]
        assert a.candidate_path(fold,sid)==b.candidate_path(fold,sid)

def test_frame_rotates_with_cameras():
    RT=np.tile(np.eye(4)[:3],(3,1,1));g=np.array([.2,.3,1.]);g/=np.linalg.norm(g)
    B=local_frame(g,RT);R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    new=RT.copy();new[:,:,:3]=RT[:,:,:3]@R.T
    np.testing.assert_allclose(local_frame(R@g,new),R@B,atol=1e-6)
