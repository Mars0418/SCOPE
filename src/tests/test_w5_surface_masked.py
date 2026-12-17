import copy
import numpy as np
import pytest
import torch
from cvgte.model import RayMarchingDecoder,self_supervised_loss
from cvgte.model_surface_masked import SurfaceDecoder
from cvgte.uniform_decode import decode_prediction

def fixture():
    torch.manual_seed(7)
    args=dict(semantic_dim=5,cameras=2,depth_dim=4,hidden=8)
    old=RayMarchingDecoder(**args);new=SurfaceDecoder(**args)
    new.load_state_dict(old.state_dict())
    points=torch.tensor([[[0.,0.,2.],[.1,0.,2.],[0.,.2,2.],[.2,.2,3.]]])
    k=torch.tensor([[20.,0.,16.],[0.,20.,16.],[0.,0.,1.]])[None,None].repeat(1,2,1,1)
    rt=torch.eye(4)[:3][None,None].repeat(1,2,1,1)
    cache=dict(query_xyz_m=points,K=k,RT=rt,image_hw=torch.tensor([[[32.,32.],[32.,32.]]]),
        semantic=torch.randn(1,2,5,4,4),depth_m=torch.full((1,2,32,32),2.5),
        depth_valid=torch.ones(1,2,32,32,dtype=torch.bool),scene_scale_m=torch.tensor([10.]))
    labels=dict(uv=torch.tensor([[[.5,.5],[.5,.5]]]),location_valid=torch.ones(1,2,dtype=torch.bool),
        inout=torch.ones(1,2),inout_valid=torch.ones(1,2,dtype=torch.bool))
    return old,new,cache,labels
def pad(cache,n=7):
    x=dict(cache);q=cache["query_xyz_m"].shape[1]
    x["query_xyz_m"]=torch.cat([cache["query_xyz_m"],torch.full((1,n-q,3),999.)],1)
    x["query_mask"]=torch.arange(n)[None]<q
    return x
def test_all_real_equivalence():
    old,new,x,y=fixture();base=old(x)
    x["query_mask"]=torch.ones(1,4,dtype=torch.bool);got=new(x)
    assert old.state_dict().keys()==new.state_dict().keys()
    for k in base:torch.testing.assert_close(base[k],got[k])
def test_padding_zero_and_loss_equivalence():
    old,new,x,y=fixture();base=old(x);padded=pad(x);got=new(padded)
    assert (got["probabilities"][:,4:]==0).all()
    torch.testing.assert_close(base["probabilities"],got["probabilities"][:,:4])
    torch.testing.assert_close(base["gaze_xyz_m"],got["gaze_xyz_m"])
    torch.testing.assert_close(base["inout_probability"],got["inout_probability"])
    torch.testing.assert_close(self_supervised_loss(base,y)[0],self_supervised_loss(got,y)[0])
def test_gradient_equivalence():
    old,new,x,y=fixture()
    self_supervised_loss(old(x),y)[0].backward()
    self_supervised_loss(new(pad(x)),y)[0].backward()
    for (ka,a),(kb,b) in zip(old.named_parameters(),new.named_parameters()):
        assert ka==kb and torch.isfinite(b.grad).all()
        torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-5)
def test_batch_invariance_different_counts():
    _,model,x,y=fixture();short=dict(x,query_xyz_m=x["query_xyz_m"][:,:1])
    one=model(dict(short,query_mask=torch.ones(1,1,dtype=torch.bool)))
    left=pad(short,4);right=dict(x,query_mask=torch.ones(1,4,dtype=torch.bool))
    batch={k:torch.cat([left[k],right[k]],0) for k in left}
    both=model(batch)
    torch.testing.assert_close(one["gaze_xyz_m"][0],both["gaze_xyz_m"][0])
    torch.testing.assert_close(one["inout_probability"][0],both["inout_probability"][0])
def test_empty_is_explicit_error():
    _,model,x,y=fixture();x["query_mask"]=torch.zeros(1,4,dtype=torch.bool)
    with pytest.raises(ValueError,match="abstention"):model(x)
def test_decode_ignores_padding():
    _,model,x,y=fixture();x=pad(x);pred=model(x)
    for method in ["global_mean","argmax"]:
        got=decode_prediction(pred,x,method,gamma=model.gate_gamma)
        assert torch.isfinite(got["gaze_xyz_m"]).all()
        if method=="argmax":assert got["peak_index"].item()<4
        else:torch.testing.assert_close(got["inout_probability"],pred["inout_probability"])
def test_false_padding_cannot_affect_output():
    _,model,x,y=fixture();a=pad(x)
    b={k:v.clone() for k,v in a.items()};b["query_xyz_m"][:,4:]=0.
    pa,pb=model(a),model(b)
    for k in ["gaze_xyz_m","probabilities","inout_probability"]:
        torch.testing.assert_close(pa[k],pb[k])
