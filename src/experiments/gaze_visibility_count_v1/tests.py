"""Behavioral invariants for absolute visibility, soft cone and candidate identity."""
import math
import numpy as np
import torch
from torch import nn
from cvgte.model_w7_person_view import masked_softmax
from .model import absolute_fusion,soft_cone,InteractionBlock
from experiments.gaze_interaction_v1 import sampling

def run():
    query=torch.tensor([[[1.,-1.,0.,0.]]]);visual=torch.tensor([[[0.,0.,1.,-1.]]])
    norm=nn.LayerNorm(4);checks={}
    for views in [1,6]:
        logits=torch.zeros(1,1,2,views);mask=torch.ones_like(logits,dtype=torch.bool)
        for w in [1.,.1,0.]:
            visibility=torch.full((1,views,1),w)
            weights=masked_softmax(logits+math.log(max(w,1e-30)),mask,-1)
            fused,c,residual=absolute_fusion(query,visual,visibility,weights,norm)
            torch.testing.assert_close(c,torch.full((1,1),w))
            torch.testing.assert_close(residual,visual*w)
            if w==0:torch.testing.assert_close(fused,norm(query))
            checks[f'{views}_views_w{w}']=float((fused-norm(query)).norm())
        assert checks[f'{views}_views_w0.0']<checks[f'{views}_views_w0.1']<checks[f'{views}_views_w1.0']
    directions=torch.tensor([[[0.,0.,1.],[.5,0.,math.sqrt(.75)],[0.,0.,-1.]]])
    current=torch.tensor([[0.,0.,1.]],requires_grad=True)
    cone=soft_cone(directions,current)
    torch.testing.assert_close(cone,torch.tensor([[1.,.02+.98*math.exp(-2),.02]]))
    cone.sum().backward();assert torch.isfinite(current.grad).all()
    torch.manual_seed(7);block=InteractionBlock(16,4,cone=True)
    q=torch.randn(2,16,requires_grad=True);h=torch.randn(2,7,16,requires_grad=True)
    geometry=torch.randn(2,7,9);direction=torch.nn.functional.normalize(torch.randn(2,7,3),dim=-1)
    mask=torch.ones(2,7,dtype=torch.bool);mask[:,-1]=False
    qq,hh,att=block(q,h,geometry,direction,torch.tensor([[0.,0.,1.]]).repeat(2,1),mask)
    assert (att[:,-1]==0).all();torch.testing.assert_close(hh[:,-1],h[:,-1])
    (qq.square().mean()+hh.square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in block.parameters())
    assert block.q.weight.grad.abs().sum()>0 and block.reverse_gate.weight.grad.abs().sum()>0
    rng=np.random.default_rng(42);cloud=rng.normal(size=(500,3)).astype(np.float32);cloud[:,2]+=2
    for n in [50,100,1200]:
        points,ids,_=sampling.select(cloud,np.zeros(3),[0,0,1],[.01,20],2,'invariant',n)
        p2,i2,_=sampling.select(cloud,np.zeros(3),[0,0,1],[.01,20],2,'invariant',n)
        assert len(points)==min(n,500) and len(np.unique(ids))==len(ids)
        assert np.array_equal(points,cloud[ids]) and np.array_equal(ids,i2) and np.array_equal(points,p2)
    print('VISIBILITY_CONE_INVARIANTS_PASSED',checks,flush=True)
    return checks
