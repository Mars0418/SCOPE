"""Geometry, density, masks, bidirectional gradients and label isolation."""
import numpy as np
import torch
from . import sampling
from .model import InteractionBlock


def run():
    theta=np.deg2rad(np.array([0,5,15,30,60,90,180.]))
    rho=sampling.density(theta)
    assert rho[0]==1 and np.all(np.diff(rho)<=0) and rho[-1]>=.02
    rng=np.random.default_rng(42);cloud=[]
    for degree in [0,30,60,90]:
        a=np.deg2rad(degree);center=2*np.array([np.sin(a),0,np.cos(a)])
        right=np.array([np.cos(a),0,-np.sin(a)])
        cloud.append(center+rng.uniform(-.15,.15,(1600,1))*right+rng.uniform(-.15,.15,(1600,1))*[0,1,0])
    cloud=np.concatenate(cloud).astype(np.float32)
    p,ids,meta=sampling.select(cloud,np.zeros(3),[0,0,1],[.1,4],2,'synthetic',400)
    counts=np.bincount(ids//1600,minlength=4)
    assert counts[0]>counts[1]>counts[2] and counts[3]>0,counts
    p2,ids2,_=sampling.select(cloud,np.zeros(3),[0,0,1],[.1,4],2,'synthetic',400)
    assert np.array_equal(ids,ids2) and np.array_equal(p,cloud[ids]) and len(np.unique(ids))==400
    for n in [0,3]:
        p,ids,_=sampling.select(cloud[:n],np.zeros(3),[0,0,1],[.1,4],2,'short',400)
        assert len(p)==n and np.array_equal(p,cloud[:n][ids])
    # Reverse messages must depend on individual points, with valid gradients.
    torch.manual_seed(1);block=InteractionBlock(16,4)
    q=torch.randn(2,16,requires_grad=True);h=torch.randn(2,7,16,requires_grad=True)
    geom=torch.randn(2,7,9);directions=torch.nn.functional.normalize(torch.randn(2,7,3),dim=-1)
    current=torch.tensor([[0.,0.,1.],[0.,0.,1.]])
    mask=torch.ones(2,7,dtype=torch.bool);mask[:,-1]=False
    qq,hh,att=block(q,h,geom,directions,current,mask)
    assert (att[:,-1]==0).all();torch.testing.assert_close(att.sum(-1),torch.ones(2))
    torch.testing.assert_close(hh[:,-1],h[:,-1])
    assert not torch.allclose((hh-h)[:,0],(hh-h)[:,1])
    (qq.square().mean()+hh.square().mean()).backward()
    assert h.grad.abs().sum()>0 and q.grad.abs().sum()>0
    assert block.q.weight.grad.abs().sum()>0 and block.reverse_gate.weight.grad.abs().sum()>0
    print('INTERACTION_INVARIANTS_PASSED',counts.tolist(),flush=True)
