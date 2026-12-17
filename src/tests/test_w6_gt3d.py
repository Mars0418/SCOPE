"""W6: loss math, masking, supervision isolation, angular-only sampling."""
import copy
import inspect
import numpy as np
import pytest
import torch
from cvgte.w6_supervision import target_3d, distribution_loss
from cvgte import surface_wse as sw, w6_surface_train as w6

def sample():
    points=torch.tensor([[[0.,0.,1.],[1.,0.,1.],[2.,0.,1.],[999.,999.,999.]]])
    mask=torch.tensor([[True,True,True,False]])
    target=torch.tensor([[0.,0.,1.]])
    scale=torch.tensor([10.])
    return points,mask,target,torch.tensor([True]),scale

def test_gaussian_formula():
    p,m,t,v,s=sample();q,ok=target_3d(p,m,t,v,s)
    expected=torch.softmax(torch.tensor([0.,-2.,-8.]),0)
    torch.testing.assert_close(q[0,:3],expected)
    assert q[0,3]==0 and ok.item()
    torch.testing.assert_close(q.sum(-1),torch.ones(1))

def test_units_invariant():
    p,m,t,v,s=sample()
    a,_=target_3d(p,m,t,v,s);b,_=target_3d(p/100,m,t/100,v,s/100)
    torch.testing.assert_close(a,b)

def test_translation_rotation_invariant():
    p,m,t,v,s=sample()
    rot=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    a,_=target_3d(p,m,t,v,s)
    b,_=target_3d(p@rot+31,m,t@rot+31,v,s)
    torch.testing.assert_close(a,b)

def test_candidate_permutation():
    p,m,t,v,s=sample();order=torch.tensor([2,3,0,1])
    a,_=target_3d(p,m,t,v,s);b,_=target_3d(p[:,order],m[:,order],t,v,s)
    torch.testing.assert_close(a[:,order],b)

def test_missing_gt_and_empty_support():
    p,m,t,v,s=sample()
    for missing,mask in [(torch.tensor([False]),m),(v,torch.zeros_like(m))]:
        q,ok=target_3d(p,mask,t,missing,s)
        assert not ok.any() and not q.any() and torch.isfinite(q).all()

def test_nonfinite_invalid_gt():
    p,m,t,v,s=sample();t[:]=float("nan")
    q,ok=target_3d(p,m,t,v,s)
    assert not ok.any() and not q.any() and torch.isfinite(q).all()

def test_gt_outside_support_not_dropped():
    p,m,t,v,s=sample();t[:]=1000000
    q,ok=target_3d(p,m,t,v,s)
    assert ok.item() and torch.isfinite(q).all() and q[0,3]==0
    torch.testing.assert_close(q.sum(-1),torch.ones(1))

def test_padding_near_gt_still_zero():
    p,m,t,v,s=sample();p[0,3]=t
    q,ok=target_3d(p,m,t,v,s)
    assert q[0,3]==0

def fixture():
    p,m,t,v,s=sample()
    logits=torch.zeros(1,4,requires_grad=True)
    logp=torch.log_softmax(logits.masked_fill(~m,-1e8),-1)
    io=torch.zeros(1,2,requires_grad=True)
    pred=dict(valid=m[:,None].repeat(1,2,1),log_probabilities=logp,inout_probability=io.sigmoid())
    labels=dict(target_xyz=t,target_valid=v,inout=torch.ones(1,2),inout_valid=torch.ones(1,2,dtype=torch.bool))
    cache=dict(query_xyz_m=p,query_mask=m,scene_scale_m=s)
    return logits,io,pred,labels,cache

def test_gradient_encourages_nearest_point():
    logits,io,pred,lab,c=fixture()
    loss,d=distribution_loss(pred,lab,c);loss.backward()
    assert torch.isfinite(loss) and logits.grad[0,0]<0 and logits.grad[0,2]>0 and logits.grad[0,3]==0
    assert torch.isfinite(io.grad).all()

def test_missing3d_only_bce():
    logits,io,pred,lab,c=fixture();lab["target_valid"][:]=False
    loss,d=distribution_loss(pred,lab,c);loss.backward()
    assert d["spatial_samples"]==0 and d["kl"]==0 and logits.grad.abs().sum()==0
    assert io.grad.abs().sum()>0 and d["inout_views"]==2

def test_no_2d_roi_or_depth_target():
    logits,io,pred,lab,c=fixture();_,d=distribution_loss(pred,lab,c)
    lab["uv"]=torch.full((1,2,2),float("nan"))
    pred["delta"]=torch.full((1,2,4),999.)
    _,other=distribution_loss(pred,lab,c)
    torch.testing.assert_close(d["target_distribution"],other["target_distribution"])

def test_near_far_removed_angles_retained():
    cloud=np.array([[0,0,.001],[0,0,2],[0,0,100000],[0,0,-2],[20,0,1]],np.float32)
    pts,ids,meta=sw.select_surface(cloud,np.zeros(3),[0,0,1],12,(0,np.inf),10,"synthetic")
    assert set(ids)=={0,1,2} and len(pts)==3
    assert "(0.,np.inf)" in inspect.getsource(w6.setup)

def test_loss_scale_validation():
    p,m,t,v,s=sample()
    with pytest.raises(ValueError):target_3d(p,m,t,v,s*0)

def test_test_labels_rejected():
    with pytest.raises(AssertionError,match="Test GT"):
        w6.supervision_labels("Kitchen",[dict(sample_id="test",split="test")])

def test_missing_label_keys_no_eye():
    d=w6.label_arrays3d(dict(target_xyz=[1,2,3],target_valid=True,inout=[1]*6,inout_valid=[True]*6))
    assert set(d)=={"target_xyz","target_valid","inout","inout_valid"}

def test_original_source_hashes_unchanged():
    import json
    from cvgte.training import file_hash
    hashes=json.loads((w6.w5.OUT/"source_hashes.json").read_text())
    assert all(file_hash(w6.ROOT/k)==v for k,v in hashes.items())

def test_empty_tensor_q_valid():
    p,m,t,v,s=sample()
    q,ok=target_3d(p,torch.zeros_like(m),t,v,s)
    assert torch.isfinite(q).all() and q.sum()==0
