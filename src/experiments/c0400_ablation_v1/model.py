"""Only the angular term in gaze-to-point attention changes; all parameter names/init stay identical."""
import math
import torch
from torch.nn import functional as F
from cvgte.model_w7_person_view import masked_softmax
from cvgte.training import seed_everything
from experiments.gaze_visibility_count_v1.model import InteractionBlock,InteractionScorer

class AblationBlock(InteractionBlock):
 def forward(self,q,points,geometry,directions,current,mask):
  if self.mode=='soft' and self.sigma==15.:
   self.last_fallback=torch.zeros(len(q),dtype=torch.bool,device=q.device)
   return super().forward(q,points,geometry,directions,current,mask)
  B,N,D=points.shape;dh=D//self.heads
  query=self.q(q).reshape(B,self.heads,dh)
  key=self.k(points).reshape(B,N,self.heads,dh).transpose(1,2)
  value=self.v(points).reshape(B,N,self.heads,dh).transpose(1,2)
  score=(query[:,:,None,:]*key).sum(-1)/math.sqrt(dh)
  amask=mask
  self.last_fallback=torch.zeros(B,dtype=torch.bool,device=q.device)
  if self.mode!='none':
   cur=current[:,None,:].expand_as(directions)
   theta=torch.atan2(torch.linalg.vector_norm(torch.cross(directions,cur,dim=-1),dim=-1),
                     (directions*cur).sum(-1).clamp(-1,1))
   if self.mode=='soft':
    prior=.02+.98*torch.exp(-.5*(theta/math.radians(self.sigma))**2)
    score=score+F.softplus(self.angular_strength)*prior[:,None,:].log()
   elif self.mode=='hard':
    amask=mask&(theta<=math.radians(self.half_angle))
    empty=~amask.any(-1);self.last_fallback=empty
    nearest=theta.masked_fill(~mask,float('inf')).argmin(-1)
    fallback=torch.zeros_like(amask).scatter(1,nearest[:,None],True)
    amask=torch.where(empty[:,None],fallback,amask)
   else:raise ValueError(self.mode)
  weights=masked_softmax(score,amask[:,None,:].expand(-1,self.heads,-1),-1)
  update=(weights[...,None]*value).sum(-2).reshape(B,D)
  q=self.query_norm(q+self.output(update));q=self.ff_norm(q+self.feedforward(q))
  context=torch.cat([points,q[:,None,:].expand(-1,N,-1),geometry],-1)
  update=torch.sigmoid(self.reverse_gate(context))*self.reverse_value(context)
  points=points+self.reverse_scale*update*mask[...,None]
  return q,points,weights.mean(1)

class AblationScorer(InteractionScorer):
 def configure(self,spec):
  for block in self.blocks:
   block.__class__=AblationBlock
   block.mode=spec['attention'];block.sigma=spec['attention_sigma'];block.half_angle=spec.get('hard_half_angle',15.)
  return self
 def forward(self,cache):
  p=super().forward(cache)
  p['hard_attention_fallback']=torch.stack([b.last_fallback for b in self.blocks[:self.rounds]],-1)
  return p

def build(spec,seed):
 seed_everything(seed)
 args=dict(rounds=2,occlusion=True,semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=True,cone=True)
 return AblationScorer(**args).configure(spec),args
