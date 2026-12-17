import os,sys,json,hashlib,time,random,datetime,subprocess
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
SOURCE=ROOT/'third_party/gazed_official_source_v1';OUT=ROOT/'outputs/gazed_gfie_v1';WEIGHTS=ROOT/'models/gazed_official_v1'
sys.path.insert(0,str(SOURCE))
from common.loss import mean_angular_error
from common.gaze_dformer import GazeTransformer
from common.diff_pipeline import DiffPipeGaze
from mvn.models import pose_hrnet
from mvn.utils.cfg import config,update_config
from diffusers import DDIMScheduler

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,d):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
start=time.time();torch.set_num_threads(2)
checks=[]
for angle in [0,30,90,180]:
 # The official metric first averages hypotheses, then subtracts predicted eyes.
 target=torch.zeros(1,1,20,3); target[0,0,15]=torch.tensor([1.,2.,3.]);target[0,0,17]=torch.tensor([1.,2.,3.]);target[0,0,-1]=torch.tensor([1.3,2.,3.])
 pred=torch.zeros(1,1,20,1,20,3);pred[:,:,:,:,15]=torch.tensor([4.,5.,6.]);pred[:,:,:,:,17]=torch.tensor([4.,5.,6.])
 a=np.radians(angle);pred[:,:,:,:,-1]=torch.tensor([4.+.3*np.cos(a),5.+.3*np.sin(a),6.])
 observed=float(mean_angular_error(pred,target,15,17)[0].item());assert abs(observed-angle)<.03,(angle,observed)
 checks.append(dict(expected_deg=angle,official_deg=observed))
# Symmetric +/-30-degree hypotheses average to zero angular error, not 30 degrees.
target=torch.zeros(1,1,20,3);target[0,0,-1,0]=.3
pred=torch.zeros(1,1,20,1,20,3)
for h in range(20):
 a=np.radians(30 if h%2 else -30)
 pred[0,0,h,0,-1]=torch.tensor([.3*np.cos(a),.3*np.sin(a),0.])
observed=float(mean_angular_error(pred,target,15,17)[0].item());assert observed<.03
checks.append(dict(case='average_hypotheses_before_angle',expected_deg=0,official_deg=observed))
save('metric_validation.json',dict(status='passed',checks=checks,scope='Synthetic known-angle checks only; no dataset performance measurement',formula='degrees(acos(clip(dot(normalize(mean_h(gaze_joint)-mean_h(mean_eyes)),normalize(target_direction)),-1,1)))',source_sha256=sha(SOURCE/'common/loss.py')))
print('METRIC_PASS',checks,flush=True)
if '--metric-only' in sys.argv:sys.exit(0)
assert torch.cuda.is_available(),'Submit through Slurm'
runtime=dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
runtime['slurm_detail']=subprocess.check_output(['scontrol','show','job','-d',os.environ['SLURM_JOB_ID']],text=True)
save('runtime_'+os.environ['SLURM_JOB_ID']+'.json',runtime)
print('RUNTIME',json.dumps(runtime),flush=True)
random.seed(1234);np.random.seed(1234);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
update_config(str(SOURCE/'config/gfie.yaml'))
provenance=json.loads((OUT/'weight_provenance.json').read_text())
for record in provenance:assert sha(WEIGHTS/record['name'])==record['sha256']
assert len(provenance)==2
net=GazeTransformer(num_joints=20,drop_path_rate=0)
ckpt=torch.load(WEIGHTS/'best_gfie.bin',map_location='cpu',weights_only=True)
print('CHECKPOINT_KEYS',list(ckpt),flush=True)
ret=net.load_state_dict(ckpt['model_pos'],strict=True)
backbone=pose_hrnet.get_pose_net(config.model.backbone)
state=torch.load(WEIGHTS/'pose_hrnet_w32_256x192.pth',map_location='cpu',weights_only=True)
unused_backbone_head=sorted(set(state)-set(backbone.state_dict()))
assert unused_backbone_head==['final_layer.bias','final_layer.weight'],unused_backbone_head
# The official backbone forward omits the COCO heatmap head, and test.py uses strict=False.
# Match every tensor in the active backbone strictly, allowing only those two unused keys.
retback=backbone.load_state_dict({k:v for k,v in state.items() if k not in unused_backbone_head},strict=True)
net=net.cuda().eval();backbone=backbone.cuda().eval()
scheduler=DDIMScheduler(num_train_timesteps=100);scheduler.set_timesteps(20,device='cuda');scheduler.config.prediction_type='epsilon'
pipe=DiffPipeGaze(net,scheduler).to('cuda')
# Synthetic input checks only. These values must never be reported as benchmark samples.
with torch.inference_mode():
 images=torch.randn(1,3,256,192,device='cuda');pose2d=torch.zeros(1,1,20,2,device='cuda');pose_crop=torch.zeros(1,20,2,device='cuda')
 objects=torch.randn(1,300,256,device='cuda');center=torch.tensor([[0.,0.,192.,256.]],device='cuda')
 features=backbone(images)
 random_noise=torch.randn(1,20,1,20,3).cuda()
 pred=pipe(random_noise,pose2d,pose_crop,features,objects,center)
 assert pred.shape==(1,20,20,1,20,3),pred.shape
 assert torch.isfinite(pred).all()
 mean=pred[:,-1].mean(1);direction=mean[:,:,-1]-(mean[:,:,15]+mean[:,:,17])/2
 norm=torch.linalg.vector_norm(direction,dim=-1);assert (norm>1e-8).all()
result=dict(status='passed',scope='Synthetic inference smoke test, NOT GFIE accuracy validation',benchmark_mae_deg=None,source_commit=json.loads((SOURCE/'SOURCE_PROVENANCE.json').read_text())['commit'],weights=provenance,strict_model_state_dict=True,strict_backbone_active_state_dict=True,unused_backbone_head_keys=unused_backbone_head,prediction_shape=list(pred.shape),finite=True,sampling_steps=20,hypotheses=20,seed=1234,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),elapsed_seconds=time.time()-start,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
save('model_validation.json',result);print('MODEL_SMOKE_PASS',json.dumps(result),flush=True)
