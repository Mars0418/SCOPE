import argparse,concurrent.futures,datetime,time,sys,os
import numpy as np
from PIL import Image
import torch
from common import *
sys.path.insert(0,str(OFFICIAL))
from models.gazenet import GazeNet
parser=argparse.ArgumentParser();parser.add_argument('--fold',required=True,choices=FOLDS);parser.add_argument('--limit',type=int,default=0);args=parser.parse_args()
torch.set_num_threads(2);torch.manual_seed(0)
protocol=json.loads((OUT/'protocol.json').read_text())
for p,h in protocol['source_hashes'].items():assert sha(p)==h,('source_changed',p)
for p in [WEIGHT,OUT/'inputs'/f'{args.fold}.jsonl']:assert sha(p)==protocol['files'][str(p)]
assert torch.cuda.is_available(),'GPU required; launch via Slurm'
model=GazeNet(n_frames=7)
checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=True)
state=checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
model.load_state_dict(state,strict=True);model.cuda().eval()
assert model.gazemodule.lstm.batch_first is False
rows=readl(OUT/'inputs'/f'{args.fold}.jsonl')
out=OUT/('smoke' if args.limit else 'runs')/args.fold;out.mkdir(parents=True,exist_ok=True)
atomic(out/'runtime.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),weight_sha256=sha(WEIGHT),protocol_sha256=sha(OUT/'protocol.json')))
if args.limit:rows=rows[:args.limit]
done={r['sample_id']:r for r in readl(out/'predictions.jsonl')} if (out/'predictions.jsonl').exists() else {}
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
def load_view(v):
 if v['input_status']!='ok':return v,None,None,v['input_status']
 try:
  x1,y1,x2,y2=v['crop_bbox_xyxy'];w,h=x2-x1,y2-y1
  with Image.open(v['image']) as raw:
   if raw.size!=(v['width'],v['height']):raise ValueError('image_size_mismatch')
   im=raw.convert('RGB').crop((x1,y1,x2,y2)).resize((192,256),Image.Resampling.BILINEAR)
  arr=(np.array(im,dtype=np.float32)/255-mean)/std
  hb=np.array(v['head_bbox_xyxy'],np.float64)-np.array([x1,y1,x1,y1]);hb*=np.array([192/w,256/h,192/w,256/h])
  hb=hb.astype(np.int64);hb[[0,2]]=np.clip(hb[[0,2]],0,192);hb[[1,3]]=np.clip(hb[[1,3]],0,256)
  mask=np.zeros((1,256,192),np.float32);mask[:,hb[1]:hb[3],hb[0]:hb[2]]=1
  if not mask.any():raise ValueError('empty_head_mask')
  return v,arr.transpose(2,0,1).copy(),mask,None
 except Exception as e:return v,None,None,type(e).__name__+':'+str(e)[:160]
start=time.time()
with (out/'predictions.jsonl').open('a',buffering=1) as fp,concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
 for n,row in enumerate(rows):
  sid=row['sample_id']
  if sid in done:continue
  views=[];directions=[];weights=[]
  for v,im,mask,error in pool.map(load_view,row['views']):
   rec=dict(camera=v['camera'],camera_index=v['camera_index'],status=error or 'ok')
   if error:views.append(rec);continue
   x=torch.from_numpy(im)[None,None].repeat(1,7,1,1,1).cuda()
   m=torch.from_numpy(mask)[None,None].repeat(1,7,1,1,1).cuda()
   dv=torch.zeros((1,7,2),device='cuda')
   pred,head,body=model(x,m,dv)
   dc=pred['direction'][0,3].cpu().numpy();k=float(pred['kappa'][0,3,0].cpu())
   if not np.isfinite(dc).all() or not np.isfinite(k):raise RuntimeError('nonfinite official model output '+sid+' '+v['camera'])
   dc=unit(dc);R=np.asarray(v['RT'],float)[:,:3];t=np.asarray(v['RT'],float)[:,3]
   dw=unit(R.T@dc);center=-R.T@t
   assert np.max(np.abs(R@dw-dc))<1e-5
   w=max(float(dw@unit(center-np.asarray(row['eye_input']))),0.)+.15
   rec.update(camera_direction=dc.tolist(),world_direction=dw.tolist(),kappa=k,weight=w,crop_bbox_xyxy=v['crop_bbox_xyxy'])
   directions.append(dw);weights.append(w);views.append(rec)
  result=dict(sample_id=sid,fold=args.fold,views=views,usable_views=len(directions))
  if directions:
   d=np.stack(directions);result.update(status='ok',gafa_w1=unit((np.array(weights)[:,None]*d).sum(0)).tolist(),gafa_equal=unit(d.sum(0)).tolist())
  else:result.update(status='abstain',reason='no_usable_view')
  fp.write(json.dumps(result,allow_nan=False)+'\n');done[sid]=result
  if n%20==0:print('PROGRESS',args.fold,n+1,'/',len(rows),'elapsed_s',round(time.time()-start,1),flush=True)
assert set(done)=={r['sample_id'] for r in rows}
atomic(out/'completed.json',dict(status='complete',count=len(done),abstentions=sum(r['status']!='ok' for r in done.values()),elapsed_s=time.time()-start,predictions_sha256=sha(out/'predictions.jsonl'),protocol_sha256=sha(OUT/'protocol.json'),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print('COMPLETE',args.fold,len(done),flush=True)
