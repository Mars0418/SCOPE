"""No data/GT/GPU required: W2 uncertainty response, invariance and paired loop."""
import inspect
import numpy as np
import pytest
from cvgte import w_series as w1, w2_adaptive_cone as w2
from cvgte.geometry import cone_rays
from cvgte.surface_sampling import queries


def evidence(n=4,q=.5,deviation=0.):
    angles=np.deg2rad(np.linspace(-deviation,deviation,n)) if n>1 else np.zeros(1)
    dirs=np.stack([np.sin(angles),np.zeros(n),np.cos(angles)],1)
    return np.full(n,q),np.full(n,1/n),dirs,np.array([0.,0.,1.])


def test_weaker_views_widen_search():
    assert w2.adaptive_cone(*evidence(q=.1))['theta_degrees']>w2.adaptive_cone(*evidence(q=.9))['theta_degrees']


def test_single_view_wider_than_multiple_equal_good_views():
    one=w2.adaptive_cone(*evidence(n=1,q=.9))
    many=w2.adaptive_cone(*evidence(n=6,q=.9))
    assert one['theta_degrees']>many['theta_degrees']
    assert np.isclose(one['N_eff'],1) and np.isclose(many['N_eff'],6)


def test_direction_disagreement_widens_search():
    assert w2.adaptive_cone(*evidence(deviation=35))['theta_degrees']>w2.adaptive_cone(*evidence())['theta_degrees']


def test_locked_formula():
    x=w2.adaptive_cone(*evidence(n=4,q=.5))
    assert np.isclose(x['theta_degrees'],6+12*.5+6*.5/2)
    assert np.isclose(x['D_degrees'],0)


def test_cancellation_is_logged_and_maximal():
    x=w2.adaptive_cone(*evidence(q=.9),cancellation=True)
    assert x['theta_degrees']==30 and x['cancellation_fallback']


def test_permutation_does_not_change_cone():
    q,a,g,f=evidence(n=4,deviation=40);order=[3,0,2,1]
    x=w2.adaptive_cone(q,a,g,f)
    y=w2.adaptive_cone(q[order],a[order],g[order],f)
    for key in ('theta_degrees','Q','N_eff','D_degrees'):
        assert np.isclose(x[key],y[key])


def test_global_rotation_does_not_change_cone():
    q,a,g,f=evidence(n=4,deviation=25)
    R=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
    x=w2.adaptive_cone(q,a,g,f);y=w2.adaptive_cone(q,a,g@R.T,R@f)
    assert np.isclose(x['theta_degrees'],y['theta_degrees'])


@pytest.mark.parametrize('q',[-.1,1.1,np.nan])
def test_invalid_quality_is_error_not_sample_filter(q):
    with pytest.raises(ValueError):w2.adaptive_cone(*evidence(q=q))


def test_bad_alpha_is_error():
    q,a,g,f=evidence();a[0]=2
    with pytest.raises(ValueError):w2.adaptive_cone(q,a,g,f)


@pytest.mark.parametrize('width',[6.,12.,30.])
def test_fixed_budget_and_central_direction(width):
    g=np.array([0.,0.,1.]);rays=cone_rays(g,5,width).astype(np.float32)
    np.testing.assert_allclose(rays[12],g,atol=1e-7)
    angle=np.degrees(np.arccos(rays@g))
    assert angle.max()>=width
    scene=dict(eye_xyz_m=np.zeros(3),rays_world=rays,distance_interval_m=np.array([1.,10.]),
        points_per_ray=np.int32(48),surface_counts=np.zeros(25,int))
    x,_=queries(scene,'synthetic','surface_mixed',0,42,False)
    y,_=queries(scene,'synthetic','surface_mixed',0,42,False)
    z,_=queries(scene,'synthetic','surface_mixed',1,42,True)
    assert x.shape==(1200,3) and np.isfinite(x).all()
    assert np.array_equal(x,y) and not np.array_equal(x,z)


@pytest.mark.parametrize('name',['Dataset','smoke','train'])
def test_runner_math_matches_w1(name):
    before=inspect.getsource(getattr(w1,name)).replace("'W1'","'W2'").replace("seed42/W1","seed42/W2")
    assert inspect.getsource(getattr(w2,name))==before
