"""Authorized C0400 single-factor ablations. All outputs stay in this isolated tree."""
from pathlib import Path
from dataclasses import dataclass
import json,hashlib,datetime,os
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/c0400_ablation_v1'
SRC=ROOT/'src/experiments/c0400_ablation_v1'
FOLDS=['Commons','Kitchen','Lab','Shop']
SEEDS=[42,43]
VARIANTS={
 'B0':dict(name='baseline',budget=400,direction='w1',attention='soft',attention_sigma=15.,sampling_sigma=15.,geometry='pi3x'),
 'D1':dict(name='mvdir_geo',direction='mvdir'),
 'A0':dict(name='no_attention_angle',attention='none'),
 'A1':dict(name='hard_attention_15',attention='hard',hard_half_angle=15.),
 'A2':dict(name='hard_attention_30',attention='hard',hard_half_angle=30.),
 'A3':dict(name='soft_attention_10',attention_sigma=10.),
 'A4':dict(name='soft_attention_30',attention_sigma=30.),
 'S1':dict(name='sampling_sigma_10',sampling_sigma=10.),
 'S2':dict(name='sampling_sigma_30',sampling_sigma=30.),
 'N1':dict(name='points_200',budget=200),
 'N2':dict(name='points_800',budget=800),
 'M1':dict(name='da3_geometry',geometry='da3'),
}
for k in list(VARIANTS)[1:]:VARIANTS[k]=dict(VARIANTS['B0'],**VARIANTS[k])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text())
@dataclass(frozen=True)
class Config:
 dataset:str
 fold:str
 variant:str
 seed:int
 def __post_init__(self):
  assert self.dataset in ['MVGT','GFIE'] and self.variant in VARIANTS and self.seed in SEEDS
  assert self.fold in (FOLDS if self.dataset=='MVGT' else ['official'])
  assert self.variant!='M1' or self.dataset=='MVGT'
 @property
 def spec(self):return dict(VARIANTS[self.variant],direction_weight=10.,geometry=('kinect' if self.dataset=='GFIE' else VARIANTS[self.variant]['geometry']))
 @property
 def run(self):return OUT/'runs'/self.dataset/self.fold/self.variant/f'seed{self.seed}'
 @property
 def uses_original(self):return self.variant in ['B0','A0','A1','A2','A3','A4'] or (self.dataset=='MVGT' and self.variant in ['N1','N2'])
 @property
 def inputs(self):return OUT/'inputs'/self.dataset/self.fold/self.variant/(f'seed{self.seed}' if self.variant=='D1' else 'shared')
 def cache(self,sid):return self.inputs/'cache'/(sid.replace('/','__')+'.npz')
 @property
 def upstream(self):
  if self.dataset=='MVGT':return ROOT/'outputs/mv_direction_fusion_v1/runs'/self.fold/'geo'/f'seed{self.seed}'/'best.pt'
  if self.seed==42:return ROOT/'outputs/mvdir_gfie_geo_v1/seed42/best_nll.pt'
  return OUT/'upstream/gfie_mvdir_seed43/best_nll.pt'
 @property
 def reuse(self):
  if self.variant!='B0' or self.seed!=42:return None
  if self.dataset=='MVGT':return ROOT/'outputs/c0400_lossweight_v1/mvgt/lam10'/self.fold/'seed42/C0400'
  return ROOT/'outputs/c0400_lossweight_v1/gfie_dataeye/lam10/seed42'
def verify_sources():
 p=load(OUT/'protocol.json')
 for rel,digest in p['sources'].items():assert sha(ROOT/rel)==digest,rel
 return p
def configs():
 return [Config(ds,f,v,s) for v in VARIANTS for ds in ['MVGT','GFIE'] if not(v=='M1' and ds=='GFIE')
         for f in (FOLDS if ds=='MVGT' else ['official']) for s in SEEDS]
def parse_config(args):return Config(args.dataset,args.fold,args.variant,args.seed)
def add_args(p):
 p.add_argument('--dataset',choices=['MVGT','GFIE'],required=True);p.add_argument('--fold',required=True)
 p.add_argument('--variant',choices=list(VARIANTS),required=True);p.add_argument('--seed',type=int,choices=SEEDS,default=42)
