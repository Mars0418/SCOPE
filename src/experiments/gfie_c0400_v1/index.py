import sys,json;sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
m=manifest();BASE.mkdir(parents=True,exist_ok=True);json.dump(m,open(BASE/'manifest.json','w'))
import collections;print(len(m),collections.Counter(r['split'] for r in m),'scenes',{s:len({r['scene'] for r in m if r['split']==s}) for s in ['train','val','test']})
