"""C0400-DC: C0400 InteractionScorer + per-sample direction confidence c (standardized log kappa, input-only).
(a) c -> MLP embedding added to the initial gaze token (person + direction embedding); last layer zero-init.
(b) soft-cone width per sample and per round: sigma_b = 15deg * exp(alpha_r * c_b), alpha_r zero-init (clamped x0.25..x4).
At initialization outputs are bitwise identical to C0400 (original parameters are built first with the same RNG stream)."""
import math,torch
from torch import nn
from torch.nn import functional as F
from experiments.gaze_visibility_count_v1.model import InteractionScorer,InteractionBlock
from cvgte.model_w7_person_view import masked_softmax

def soft_cone_scaled(directions,current,scale):
    current=current[:,None,:].expand_as(directions)
    cosine=(directions*current).sum(-1).clamp(-1,1)
    sine=torch.linalg.vector_norm(torch.cross(directions,current,dim=-1),dim=-1)
    theta=torch.atan2(sine,cosine)
    return .02+.98*torch.exp(-.5*(theta/math.radians(15.)/scale[:,None])**2)

class DCBlock(InteractionBlock):
    def forward(self,q,points,geometry,directions,current,mask):
        B,N,D=points.shape;dh=D//self.heads
        query=self.q(q).reshape(B,self.heads,dh)
        key=self.k(points).reshape(B,N,self.heads,dh).transpose(1,2)
        value=self.v(points).reshape(B,N,self.heads,dh).transpose(1,2)
        score=(query[:,:,None,:]*key).sum(-1)/math.sqrt(dh)
        assert self.cone
        scale=torch.exp((self.width_alpha*self._c).clamp(-math.log(4.),math.log(4.)))
        score=score+F.softplus(self.angular_strength)*soft_cone_scaled(directions,current,scale)[:,None,:].log()
        weights=masked_softmax(score,mask[:,None,:].expand(-1,self.heads,-1),-1)
        update=(weights[...,None]*value).sum(-2).reshape(B,D)
        q=self.query_norm(q+self.output(update));q=self.ff_norm(q+self.feedforward(q))
        context=torch.cat([points,q[:,None,:].expand(-1,N,-1),geometry],-1)
        update=torch.sigmoid(self.reverse_gate(context))*self.reverse_value(context)
        points=points+self.reverse_scale*update*mask[...,None]
        return q,points,weights.mean(1)

class DCScorer(InteractionScorer):
    def __init__(self,embed=True,width=True,**kw):
        super().__init__(**kw)                     # identical RNG consumption to C0400 for all original parameters
        self.use_embed,self.use_width=embed,width
        D=self.dimension
        self.confidence_embedding=nn.Sequential(nn.Linear(1,D),nn.GELU(),nn.Linear(D,D))
        nn.init.zeros_(self.confidence_embedding[2].weight);nn.init.zeros_(self.confidence_embedding[2].bias)
        for b in self.blocks:
            b.__class__=DCBlock;b.width_alpha=nn.Parameter(torch.tensor(0.))
        self.direction_embedding.register_forward_hook(self._add_confidence)
    def _add_confidence(self,module,inputs,output):
        if not self.use_embed:return output
        return output+self.confidence_embedding(self._c[:,None])
    def forward(self,cache):
        c=cache['direction_confidence'].float();self._c=c
        for b in self.blocks:b._c=c if self.use_width else torch.zeros_like(c)
        return super().forward(cache)
