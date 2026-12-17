"""Isolated real-data end-to-end preflight; never writes formal experiment metrics."""
from argparse import Namespace
import json,time
import numpy as np
import torch
from . import production_data as data,production_prepare as prep,production_train as train
from .production_data import ROOT,save_json,save_npz

def main():
 from cvgte.adapters import GaTDirection
 full=data.OUT;smoke=ROOT/'outputs/person_candidate_gated_v1/verification/pipeline_preflight_coverage';smoke.mkdir(parents=True,exist_ok=True)
 selected={}
 for dataset,fold in [('MVGT','Lab'),('GFIE','official'),('EgoBody','wearer10')]:
  values=data.rows(dataset,fold);selected[(dataset,fold)]=[r for split in ['train','val','test'] for r in [x for x in values if x['split']==split and not data.input_reason(x,dataset)][:2]]
  if dataset=='MVGT':selected[(dataset,fold)]+=[r for split in ['train','val','test'] for r in [x for x in values if x['split']==split and data.input_reason(x,dataset)][:1]]
 del values
 data.OUT=smoke;prep.OUT=smoke
 gat=GaTDirection(ROOT,device='cuda');reports=[]
 for (dataset,fold),values in selected.items():
  path=data.rows_path(dataset,fold);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r)+'\n' for r in values))
  for row in values:
   if not data.input_reason(row,dataset):data.prepare_person(row,dataset,fold,gat)
  for seed in [42,43]:
   args=Namespace(dataset=dataset,fold=fold,seed=seed,stage='initial',device='cuda',epochs=1,patience=2,batch_size=2,lr=3e-4)
   train.run(args)
  args=Namespace(dataset=dataset,fold=fold,shard=0,shards=1,device='cpu')
  prep.candidate_setup(args);prep.candidate_shard(args);prep.finalize_candidates(args)
  for seed in [42,43]:
   train.run(Namespace(dataset=dataset,fold=fold,seed=seed,stage='refine',device='cuda',epochs=1,patience=2,batch_size=2,lr=1e-4))
  # Resume from epoch-end last.pt: repeat only final evaluation, no repeated training.
  folder=data.stage_dir(dataset,fold,42,'initial');before=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
  (folder/'completed.json').rename(folder/'completed.before_resume.json')
  train.run(Namespace(dataset=dataset,fold=fold,seed=42,stage='initial',device='cuda',epochs=1,patience=2,batch_size=2,lr=3e-4))
  after=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
  assert before['epoch']==after['epoch'] and before['position']==after['position']
  for k in before['state_dict']:torch.testing.assert_close(before['state_dict'][k],after['state_dict'][k],rtol=0,atol=0)
  reports.append(dict(dataset=dataset,fold=fold,samples=len(values),seeds=[42,43],initial='passed',candidates='passed',refine='passed',resume='passed'))
 save_json(smoke/'completed.json',dict(status='passed',checks=reports,formal_experiment=False));print('PREFLIGHT_ALL_PASSED',flush=True)
if __name__=='__main__':main()
