"""Official frozen inference; never reads eye or target labels."""
import argparse,random,time
from support import *
import torch
from torchvision import transforms
from common.gaze_dformer import GazeTransformer
from common.diff_pipeline import DiffPipeGaze
from mvn.models import pose_hrnet
from mvn.utils.cfg import config,update_config
from diffusers import DDIMScheduler

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    runtime('infer_smoke' if a.smoke else 'infer');torch.set_num_threads(2)
    random.seed(1234);np.random.seed(1234);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    update_config(str(OFFICIAL/'config/gfie.yaml'))
    net=GazeTransformer(num_joints=20,drop_path_rate=0)
    st=torch.load(WEIGHT/'best_gfie.bin',map_location='cpu',weights_only=True)
    net.load_state_dict(st['model_pos'],strict=True);net=net.cuda().eval()
    backbone=pose_hrnet.get_pose_net(config.model.backbone)
    st=torch.load(WEIGHT/'pose_hrnet_w32_256x192.pth',map_location='cpu',weights_only=True)
    extra=sorted(set(st)-set(backbone.state_dict()));assert extra==['final_layer.bias','final_layer.weight']
    backbone.load_state_dict({k:v for k,v in st.items() if k not in extra},strict=True);backbone=backbone.cuda().eval()
    scheduler=DDIMScheduler(num_train_timesteps=100);scheduler.set_timesteps(20,device='cuda');scheduler.config.prediction_type='epsilon'
    pipe=DiffPipeGaze(net,scheduler).to('cuda')
    audit=readl(OUT/('prepare_smoke.jsonl' if a.smoke else 'prepare_audit.jsonl'))
    rows=[r for r in audit if r['status']=='ok'];batch=4;ledger=[];start=time.time()
    pred_dir=OUT/('smoke_predictions' if a.smoke else 'predictions');pred_dir.mkdir(exist_ok=True)
    with torch.inference_mode(),(OUT/('infer_smoke.jsonl' if a.smoke else 'infer_audit.jsonl')).open('w') as log:
        for i in range(0,len(rows),batch):
            group=rows[i:i+batch];dat=[]
            for r in group:
                assert sha(r['input_file'])==r['sha256']
                with np.load(r['input_file']) as z:dat.append({k:z[k] for k in ['crop','pose2d','pose_crop','embedding','box']})
            images=torch.stack([transforms.functional.normalize(transforms.functional.to_tensor(z['crop']),[.485,.456,.406],[.229,.224,.225]) for z in dat]).cuda()
            p2=torch.from_numpy(np.stack([z['pose2d'] for z in dat])).cuda()[:,None]
            pc=torch.from_numpy(np.stack([z['pose_crop'] for z in dat])).cuda()/torch.tensor([96,128],device='cuda')-1
            emb=torch.from_numpy(np.stack([z['embedding'] for z in dat])).cuda()
            box=torch.from_numpy(np.stack([z['box'] for z in dat])).cuda()
            noise=torch.randn(len(group),20,1,20,3).cuda()
            pred=pipe(noise,p2,pc,backbone(images),emb,box);pred[:,:,:,:,2,:]=0
            final=pred[:,-1,:,0].cpu().numpy();assert final.shape==(len(group),20,20,3)
            mean=final.mean(1);d=mean[:,-1]-(mean[:,15]+mean[:,17])/2
            for k,r in enumerate(group):
                if np.isfinite(final[k]).all() and np.linalg.norm(d[k])>1e-10:
                    f=pred_dir/(r['sample_id'].replace('/','__')+'.npy');np.save(f,final[k])
                    record=dict(sample_id=r['sample_id'],scene=r['scene'],status='ok',direction=unit(d[k]).tolist(),predicted_joints_file=str(f),sha256=sha(f))
                else:record=dict(sample_id=r['sample_id'],scene=r['scene'],status='failed',reason='nonfinite_or_zero_predicted_direction')
                ledger.append(record);log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
            if a.smoke or (i//batch+1)%25==0:print('INFER',min(i+batch,len(rows)),len(rows),'seconds',round(time.time()-start,1),flush=True)
    summary=dict(total=len(audit),inputs_ok=len(rows),predictions_ok=sum(r['status']=='ok' for r in ledger),
        elapsed_seconds=time.time()-start,protocol_sha256=sha(OUT/'protocol.json'),script_sha256=sha(Path(__file__)),
        seed=1234,batch=4,steps=20,hypotheses=20,source_commit='f563bd6dd383ab530dffa26621ea80ec7dca3daa',
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0),job_id=os.environ.get('SLURM_JOB_ID'),completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic(OUT/('infer_smoke_summary.json' if a.smoke else 'infer_summary.json'),summary)
    print('INFER_COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
