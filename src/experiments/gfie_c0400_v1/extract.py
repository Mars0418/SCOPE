"""Stage 1 (GPU): frozen GaT raw output on the head crop (same transform as preprocess_v2) + SigLIP2 feature map (512x288 -> 18x32)."""
import os,sys,json
import numpy as np,torch,cv2
from PIL import Image
from multiprocessing.pool import ThreadPool
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
from cvgte.adapters import GaTDirection
from transformers import AutoModel
shard,nshard=int(os.environ.get('SHARD',0)),int(os.environ.get('NSHARD',1))
rows=[r for r in json.load(open(BASE/'manifest.json'))][shard::nshard]
rows=[r for r in rows if not feat_path(r['sample_id']).exists()][:int(os.environ.get('LIMIT','10**9'))] if os.environ.get('LIMIT') else [r for r in rows if not feat_path(r['sample_id']).exists()]
dev=os.environ.get('DEVICE','cuda');gat=GaTDirection(ROOT,device=dev)
sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32).vision_model.eval().to(dev)
(BASE/'features').mkdir(parents=True,exist_ok=True)
def load(r):
    raw=cv2.cvtColor(cv2.imread(r['rgb'],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return raw,cv2.resize(raw,(SW,SH),interpolation=cv2.INTER_AREA)
pool=ThreadPool(6);B=16
for i in range(0,len(rows),B):
    batch=rows[i:i+B];imgs=pool.map(load,batch)
    samples=[gat.transform({'images':[np.array(raw,copy=True)],'head_bbox':[r['head_bbox_xyxy']]})['images'] for r,(raw,_) in zip(batch,imgs)]
    with torch.inference_mode():
        out=gat.model(torch.stack(samples).to(dev))['gaze'][:,0].float().cpu().numpy()
        x=torch.from_numpy(np.stack([s for _,s in imgs])).float().div(255).permute(0,3,1,2).to(dev);x=(x-.5)/.5
        f=sig(pixel_values=x,interpolate_pos_encoding=True).last_hidden_state.reshape(len(batch),SH//16,SW//16,-1).permute(0,3,1,2).half().cpu().numpy()
    for r,g,fm in zip(batch,out,f):
        np.savez(feat_path(r['sample_id']),gat_raw=g.astype(np.float32),semantic=fm)
    if i%(B*50)==0:print(shard,i,len(rows),flush=True)
print('DONE',shard,flush=True)
