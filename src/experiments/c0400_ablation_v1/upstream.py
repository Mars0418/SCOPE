"""Train the missing GFIE MVDir seed 43 using the original unchanged training implementation."""
from .common import *
def main():
 import torch
 from experiments.mvdir_gfie_geo_v1 import train as old
 verify_sources()
 dst=OUT/'upstream/gfie_mvdir_seed43';dst.mkdir(parents=True,exist_ok=True)
 source=ROOT/'outputs/mvdir_gfie_geo_v1/seed42'
 for name in ['geometry.npz','prepared.json']:
  p=dst/name
  if not p.exists():p.symlink_to(source/name)
 old.OUT=dst;old.SEED=43;old.verify=verify_sources
 old.main()
 p=dst/'report.md'
 if p.exists():p.write_text(p.read_text().replace('seed 42','seed 43'))
 write(dst/'adaptation.json',dict(seed=43,source=str(source),original_trainer='src/experiments/mvdir_gfie_geo_v1/train.py',changed=['output directory','seed'],source_hash=sha(ROOT/'src/experiments/mvdir_gfie_geo_v1/train.py')))
if __name__=='__main__':main()
