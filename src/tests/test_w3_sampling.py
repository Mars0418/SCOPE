import inspect
import numpy as np
import pytest
from cvgte import w3_sampling as s
from cvgte import w4_sampling_train as train

def pool(n=1500):
    eye=np.array([2.,3.,4.]);g=np.array([0.,0.,1.])
    surface=s.volume_points(eye,g,20,[1,10],n,987)
    return dict(eye=eye,direction=g,theta=20.,interval=np.array([1.,10.]),scale=5.,surface=surface)

@pytest.mark.parametrize("variant",list(s.RATIOS))
def test_budget_bounds_determinism_and_epoch(variant):
    p=pool()
    a,ma=s.candidates(p,"synthetic",variant)
    b,_=s.candidates(p,"synthetic",variant,epoch=88,jitter=False)
    c,_=s.candidates(p,"synthetic",variant,epoch=1,jitter=True)
    assert a.shape==(1200,3) and np.isfinite(a).all()
    assert np.array_equal(a,b) and not np.array_equal(a,c)
    assert s.inside(a,p["eye"],p["direction"],p["theta"],[.999,10.001]).all()
    assert ma["actual_surface"]==s.RATIOS[variant][1]
    assert len(np.unique(a,axis=0))==1200

def test_volume_radial_cdf():
    x=s.volume_points(np.zeros(3),[0,0,1],30,[2,10],1200,42)
    rho=np.linalg.norm(x,axis=1)
    assert abs(np.mean((rho**3-8)/(1000-8))-.5)<.025
    assert (rho>=2).all() and (rho<=10).all()

def test_no_25_ray_grid():
    x=s.volume_points(np.zeros(3),[0,0,1],20,[1,10],1200,42)
    slopes=np.round(x[:,:2]/x[:,2,None],5)
    assert len(np.unique(slopes,axis=0))>1190

def test_voxel_original_points_and_permutation():
    p=pool();cloud=np.concatenate([p["surface"],p["surface"]])
    a,meta=s.surface_pool(cloud,p["eye"],p["direction"],20,[1,10],5)
    b,_=s.surface_pool(cloud[::-1],p["eye"],p["direction"],20,[1,10],5)
    np.testing.assert_array_equal(a,b)
    assert meta["raw_surface_points"]==3000 and len(a)<=1500
    assert set(map(tuple,a)).issubset(set(map(tuple,cloud)))

@pytest.mark.parametrize("n",[0,17,600])
def test_shortfall_explicit_no_duplicate_padding(n):
    p=pool(n);pts,meta=s.candidates(p,"test","space0_surface1200")
    assert meta["actual_surface"]==n and meta["surface_shortfall"]==1200-n
    assert pts.shape==(1200,3) and len(np.unique(pts,axis=0))==1200
    assert meta["fallback_reason"]=="insufficient_unique_surface_voxels"

def test_common_random_numbers_between_ratios():
    p=pool();a,_=s.candidates(p,"x","space1200_surface0")
    b,_=s.candidates(p,"x","space600_surface600")
    np.testing.assert_array_equal(a[:600],b[:600])

def test_sampler_no_gt_access():
    text=inspect.getsource(s)
    assert "evaluation_only" not in text and "labels2d" not in text
    p=pool();a,_=s.candidates(p,"x","space600_surface600")
    p["target_3d"]=np.array([999,999,999]);p["gt2d"]=np.zeros((6,2))
    b,_=s.candidates(p,"x","space600_surface600")
    np.testing.assert_array_equal(a,b)

def test_locked_training_contract():
    assert len(train.TASKS)==20
    assert train.METHODS==("global_mean","argmax")
    text=inspect.getsource(train.train)
    assert "run_epoch(" in text and "ds.configuration(fold)" in text
    assert "np.random.default_rng(42+epoch)" in text and 'ss.build_model(w2.SPEC,42)' in text
    assert "evaluation_only" not in text

def test_invalid_bounds():
    with pytest.raises(ValueError):s.volume_points([0,0,0],[0,0,1],20,[10,1],1200,42)
    with pytest.raises(ValueError):s.volume_points([0,0,0],[0,0,0],20,[1,10],1200,42)
