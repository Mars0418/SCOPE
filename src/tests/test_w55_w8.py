"""Regression contracts for W5.5 upper-only ablation and W8 scorer transplant."""
import numpy as np
import pytest
import torch
from cvgte import w55_p95_ablation as a,w8_w1_person_view as b,w5_surface_train as w5
from cvgte import w7_person_view_train as w7,w6_seed43_train as w643
from cvgte.w8_gt2d_supervision import legacy_geometry,distribution_loss
from cvgte.model import self_supervised_loss,target_distribution
from cvgte.model_surface_masked import SurfaceDecoder
from cvgte.w_series import state_hash
from test_w7_person_view import fixture

def inputs(device="cpu"):
    m,c,_=fixture(device)
    c["depth_m"]=torch.full((2,3,16,16),3.5,device=device)
    c["depth_valid"]=torch.ones(2,3,16,16,dtype=torch.bool,device=device)
    c["depth_valid"][:,1,5:9,5:9]=False
    lab=dict(uv=torch.full((2,3,2),.5,device=device),
        location_valid=torch.ones(2,3,dtype=torch.bool,device=device),
        inout=torch.ones(2,3,device=device),inout_valid=torch.ones(2,3,dtype=torch.bool,device=device))
    return m,c,lab

def test_only_far_bound_removed():
    assert a.radial_interval([2.,20.])==(2.,np.inf)
    cloud=np.array([[0,0,1.],[0,0,3.],[0,0,50.],[50,0,3.],[0,0,-2]],np.float32)
    pts,ids,_=a.sw.select_surface(cloud,np.zeros(3),[0,0,1],12,a.radial_interval([2,20]),10,"test")
    assert set(ids.tolist())=={1,2}
    assert np.array_equal(pts,cloud[ids])

@pytest.mark.parametrize("seed",[42,43])
def test_w55_initialization_identical_parent(monkeypatch,seed):
    monkeypatch.setattr(a,"SEED",seed)
    expected=(w5 if seed==42 else w643).build_model()[0]
    actual=a.build_model()[0]
    assert state_hash(actual)==state_hash(expected)

@pytest.mark.parametrize("seed",[42,43])
def test_w8_initialization_identical_w7(monkeypatch,seed):
    monkeypatch.setattr(b,"SEED",seed);monkeypatch.setattr(w7,"SEED",seed)
    assert state_hash(b.build_model()[0])==state_hash(w7.build_model()[0])

def test_old_target_geometry_exactly_matches():
    _,c,l=inputs()
    old=SurfaceDecoder(semantic_dim=16,cameras=3)
    p=old(c);aux=legacy_geometry(c)
    for key in ("uv","delta","valid"):
        torch.testing.assert_close(aux["legacy_"+key],p[key],atol=0,rtol=0)
    x=self_supervised_loss(p,l)[0]
    y=distribution_loss(p,dict(l,**aux),c)[0]
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert all(not v.requires_grad for v in aux.values())

def test_target_does_not_change_with_scorer_probabilities():
    m,c,l=inputs();aux=legacy_geometry(c)
    q,_=target_distribution(aux["legacy_uv"],aux["legacy_delta"],aux["legacy_valid"],l["uv"],l["location_valid"])
    old=SurfaceDecoder(semantic_dim=16,cameras=3)(c)
    expected,_=target_distribution(old["uv"],old["delta"],old["valid"],l["uv"],l["location_valid"])
    torch.testing.assert_close(q,expected,atol=0,rtol=0)
    assert (q[~aux["legacy_valid"].any(1)]==0).all()

@pytest.mark.parametrize("device",["cpu","cuda"])
def test_w8_gt2d_backward(device):
    if device=="cuda" and not torch.cuda.is_available():pytest.skip("Slurm GPU required")
    m,c,l=inputs(device);l.update(legacy_geometry(c))
    rgb={k:v for k,v in c.items() if k not in ("depth_m","depth_valid")}
    loss,_=distribution_loss(m(rgb),l,rgb);loss.backward()
    assert torch.isfinite(loss)
    assert m.semantic_projection.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)

def test_no_valid_depth_keeps_inout_bce():
    m,c,l=inputs();c["depth_valid"][:]=False;l.update(legacy_geometry(c))
    loss,detail=distribution_loss(m(c),l,c)
    assert int(detail["spatial_samples"])==0
    assert detail["inout_views"]==6 and torch.isfinite(loss)
    loss.backward()

def test_padding_target_zero():
    m,c,l=inputs();c["query_mask"][0,2:]=False;l.update(legacy_geometry(c))
    q,_=target_distribution(l["legacy_uv"],l["legacy_delta"],l["legacy_valid"],l["uv"],l["location_valid"])
    assert not q[0,2:].any()
    loss,_=distribution_loss(m(c),l,c);assert torch.isfinite(loss)

def test_reject_test_labels():
    with pytest.raises(AssertionError,match="Test GT"):
        b.supervision_labels("Kitchen",[dict(sample_id="test",split="test")])

def test_loss_config_matches():
    from cvgte.training import loss_parameters
    for fold in b.FOLDS:
        cfg=b.ds.configuration(fold)
        assert loss_parameters(cfg)==dict(kl_weight=10.,semantic_temperature=.01,surface_temperature=.05,roi=.2)
