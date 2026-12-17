"""W1 deterministic weighting and fusion contract; no GPU or dataset needed."""
import numpy as np
import pytest
from unittest.mock import patch
from cvgte.w_series import smooth_weights, fuse_views, unit_tests


def test_weight_contract():
    unit_tests()


def test_relative_weights_scale_invariance():
    x=smooth_weights([1,3,7],[.3,-.5,-.9],3)[0]
    y=smooth_weights([10,30,70],[.3,-.5,-.9],30)[0]
    np.testing.assert_allclose(x,y,atol=1e-12)


def test_view_permutation_equivariance():
    norms=np.array([1.,3.,7.]); cosine=np.array([.3,-.5,-.9]); order=np.array([2,0,1])
    expected=smooth_weights(norms,cosine,3)[0]
    actual=smooth_weights(norms[order],cosine[order],3)[0]
    np.testing.assert_allclose(actual,expected[order],atol=1e-12)


def test_no_clipping_plateau_behind_camera():
    angles=np.linspace(90,179,100)
    q=smooth_weights(np.ones(100),np.cos(np.deg2rad(angles)),1)[2]
    assert (np.diff(q)<0).all()


def inputs(gat):
    n=len(gat)
    rt=np.tile(np.c_[np.eye(3),[-1,0,0]][None],(n,1,1))
    return [{} for _ in range(n)],np.array(gat),np.ones(n,bool),rt,np.zeros(3)


def test_opposite_vectors_have_logged_non_nan_fallback():
    args=inputs([[0,0,1],[0,0,-1]])
    with patch('cvgte.w_series.crop_centre_ray',return_value=np.array([0.,0.,1.])):
        g,views,fallback=fuse_views(*args,np.array([3,3]),3)
    assert fallback and np.isfinite(g).all()
    np.testing.assert_allclose(g,[0,0,1])
    np.testing.assert_allclose([v['alpha'] for v in views],[.5,.5])


def test_identical_gazes_preserve_direction():
    args=inputs([[0,0,1],[0,0,1]])
    with patch('cvgte.w_series.crop_centre_ray',return_value=np.array([0.,0.,1.])):
        g,views,fallback=fuse_views(*args,np.array([1,5]),3)
    assert not fallback
    np.testing.assert_allclose(g,[0,0,1])
    assert views[1]['alpha']>views[0]['alpha']


def test_mismatched_view_order_stops_instead_of_dropping_sample():
    args=inputs([[0,0,1],[0,0,1]])
    with pytest.raises(ValueError,match='order'):
        fuse_views(*args,np.array([1]),3)


@pytest.mark.parametrize('r0',[0,-1,np.nan,np.inf])
def test_invalid_training_scale_rejected(r0):
    with pytest.raises(ValueError):
        smooth_weights([1,2],[0,1],r0)
