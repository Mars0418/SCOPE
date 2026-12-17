"""GFIE pretraining of the unchanged C0400 InteractionScorer (single real view padded to six). Selection: own validation loss."""
import os,sys,json,time,random
import numpy as np,torch
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *
from cvgte import factorial_train as ft
from cvgte.training import seed_everything,atomic_json,read_jsonl
from experiments.gaze_mixed400_best3d_v1 import run as r
LOSS=os.environ.get('LOSS_KIND','kl');SEED=int(os.environ.get('SEED',42));OUT=BASE/'runs'/LOSS/f'seed{SEED}';OUT.mkdir(parents=True,exist_ok=True)
if LOSS=='ed':
    from experiments.loss_compare_loso_v1.worker import ed_loss;r.loss=ed_loss
AUD={x['sample_id']:x for x in read_jsonl(BASE/'input_audit.jsonl')}
ROWS=[x for x in json.load(open(BASE/'manifest.json')) if AUD.get(x['sample_id'],{}).get('usable')]
LAB={x['sample_id']:x for s in ['train','val','test'] for x in read_jsonl(BASE/f'labels_{s}.jsonl')}
CK=('local_frame','head_uv','head_point_valid','head_valid','head_metadata')
class Dataset:
    spec=dict(direction_weight=1.)
    def __init__(s,rows,labels=True):s.rows=rows;s.labels=labels
    def usable_indices(s):return np.arange(len(s.rows))
    def batch(s,indices,device):
        items=[];chosen=[s.rows[int(i)] for i in indices];RT=RT6()
        for row in chosen:
            z=np.load(input_path(row['sample_id']));f=np.load(feat_path(row['sample_id']))
            dm=np.zeros((6,RH,RW),np.float32);dm[0]=z['depth0'].astype(np.float32)
            sem=np.zeros((6,)+f['semantic'].shape,np.float32);sem[0]=f['semantic']
            x=dict(K=np.repeat(KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([RH,RW],(6,1)).astype(np.float32),depth_m=dm,depth_valid=dm>0,
                   eye_xyz=z['eye_xyz'],scene_scale_m=z['scene_scale_m'],direction_world=z['direction_world'],semantic=sem,query_xyz_m=z['points'],query_mask=z['mask'])
            x.update({k:z[k] for k in CK});items.append(x)
        n=max(len(x['query_mask']) for x in items)
        for x in items:
            m=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,n-m),(0,0)));x['query_mask']=np.pad(x['query_mask'],(0,n-m))
        x={k:torch.from_numpy(np.stack([a[k] for a in items])).to(device) for k in items[0]}
        y=None
        if s.labels:
            lab=[ft.label_arrays(LAB[c['sample_id']]) for c in chosen];y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
        return x,y,[c['sample_id'] for c in chosen]
def evaluate(model,data,name):
    model.eval();res=[]
    with torch.no_grad():
        for i in range(0,len(data.rows),16):
            idx=np.arange(i,min(i+16,len(data.rows)));x,y,ids=data.batch(idx,'cuda');p=model(x)
            G=p['gaze_xyz_m'];T=y['target_xyz'];E=x['eye_xyz']
            e3=torch.linalg.vector_norm(G-T,dim=-1);u=lambda v:torch.nn.functional.normalize(v,dim=-1)
            af=torch.rad2deg(torch.arccos((u(G-E)*u(T-E)).sum(-1).clamp(-1,1)));ai=torch.rad2deg(torch.arccos((u(x['direction_world'])*u(T-E)).sum(-1).clamp(-1,1)))
            aa=torch.rad2deg(torch.arccos((u(p['auxiliary_direction'])*u(T-E)).sum(-1).clamp(-1,1)))
            for k,sid in enumerate(ids):res.append(dict(sample_id=sid,err_cm=float(e3[k]),final_dir_deg=float(af[k]),init_dir_deg=float(ai[k]),aux_dir_deg=float(aa[k]),gaze_xyz=G[k].tolist()))
    e=np.array([q['err_cm'] for q in res])
    summ=dict(n=len(e),mean_cm=float(e.mean()),median_cm=float(np.median(e)),within25=float((e<25).mean()),within50=float((e<50).mean()),
        init_dir_deg=float(np.mean([q['init_dir_deg'] for q in res])),final_dir_deg=float(np.mean([q['final_dir_deg'] for q in res])),aux_dir_deg=float(np.mean([q['aux_dir_deg'] for q in res])))
    with open(OUT/f'predictions_{name}.jsonl','w') as f:
        for q in res:f.write(json.dumps(q)+'\n')
    return summ
if __name__=='__main__':
    torch.set_num_threads(4)
    tr=Dataset([x for x in ROWS if x['split']=='train']);va=Dataset([x for x in ROWS if x['split']=='val']);te=Dataset([x for x in ROWS if x['split']=='test'])
    model,args,_=r.build_model('C0400',SEED);seed_everything(SEED);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    best=float('inf');bad=0;hist=[];t0=time.time();MAXEP=int(os.environ.get('EPOCHS',30));PAT=int(os.environ.get('PATIENCE',5))
    with torch.no_grad():v0=r.run_epoch(model,va,va.usable_indices())
    hist.append(dict(epoch=0,val=v0));print('EPOCH0',json.dumps(v0),flush=True)
    for ep in range(1,MAXEP+1):
        order=np.random.default_rng(SEED+ep).permutation(len(tr.rows))
        trn=r.run_epoch(model,tr,order,opt)
        with torch.no_grad():val=r.run_epoch(model,va,va.usable_indices())
        hist.append(dict(epoch=ep,train=trn,val=val,seconds=time.time()-t0));atomic_json(OUT/'history.json',hist)
        print('EPOCH',ep,'train %.3f val %.3f val3d %.1f'%(trn['loss'],val['loss'],val['distance_3d_cm']),round(time.time()-t0),flush=True)
        if val['loss']<best:best=val['loss'];bad=0;torch.save(dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args),OUT/'best_loss.pt')
        else:
            bad+=1
            if bad>=PAT:break
        torch.save(dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args),OUT/'last.pt')
    model.load_state_dict(torch.load(OUT/'best_loss.pt',weights_only=False)['state_dict'])
    out=dict(loss=LOSS,seed=SEED,best_epoch=torch.load(OUT/'best_loss.pt',weights_only=False)['epoch'],val=evaluate(model,va,'val'),test=evaluate(model,te,'test'))
    atomic_json(OUT/'result.json',out);print(json.dumps(out,indent=1),flush=True)
