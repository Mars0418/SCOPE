from runtime_bootstrap import ROOT,OUT,rebase
import json,time,contextlib,os
from pathlib import Path
import numpy as np,torch

def read(p):return json.loads(Path(p).read_text())
def tensor(x):return {k:torch.from_numpy(np.asarray(v)[None]).cuda() for k,v in x.items()}
class Timer:
 def __init__(self):self.values={}
 @contextlib.contextmanager
 def stage(self,name):
  torch.cuda.synchronize();start=time.perf_counter()
  yield
  torch.cuda.synchronize();self.values[name]=(time.perf_counter()-start)*1000
