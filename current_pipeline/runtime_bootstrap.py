"""Explicit path adapter for migrated immutable JSON manifests. No numeric values change."""
from pathlib import Path
import sys,json,os
S=Path('/mnt/nas/users/zhuzhenghan/SCOPE');ROOT=S/'runtime/4090_project';OUT=Path(__file__).resolve().parent
PREFIXES=[
('/mnt/gpu09/disk1/zhuzhenghan/mvgt',str(S/'dataset/MVGT')),
('/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE',str(ROOT)),
('/mnt/gpu09/disk2/zhuzhenghan/3DCVGTE',str(ROOT)),
('/mnt/gpu09/disk2/hanyt22/3DCVGTE',str(ROOT)),
('/mnt/gpu08/disk1/zhangyichi/3DCVGTE',str(ROOT)),
('/mnt/gpu08/disk1/zhangyichi/mvgt',str(S/'dataset/MVGT'))]

def rebase(obj):
 if isinstance(obj,str):
  for old,new in PREFIXES:
   if obj==old or obj.startswith(old+'/'):return new+obj[len(old):]
  return obj
 if isinstance(obj,list):return [rebase(x) for x in obj]
 if isinstance(obj,dict):return {k:rebase(v) for k,v in obj.items()}
 return obj
if not getattr(json,'_scope_paths',False):
 _loads=json.loads
 def loads(*args,**kw):return rebase(_loads(*args,**kw))
 json.loads=loads;json._scope_paths=True
sys.path.insert(0,str(ROOT/'src'))
os.environ['SCOPE_PROJECT_ROOT']=str(ROOT)
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')

def link(source,target):
 target=Path(target);source=Path(source)
 if not target.exists() and not target.is_symlink():target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source,target_is_directory=source.is_dir())
# Roots explicitly rebuilt from verified migrated caches.
link(S/'dataset/cache/MVGT/siglip2',ROOT/'outputs/encoder_features_v1/siglip2')
link(S/'model/map-anything',ROOT/'models/map-anything')
link(S/'model/da3-large-1.1',ROOT/'models/da3-large-1.1')
# Additional metadata arrives separately; materialize a merged view when preparation finishes.
