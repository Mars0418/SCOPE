"""GFIE C0400-DC: identical to gfie_c0400_v1/train.py (KL, seed, Adam 1e-4, <=30 epochs, patience 5, own val loss) except model + confidence input."""
import os,sys,json,time
import numpy as np,torch
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
os.environ.setdefault('LOSS_KIND','kl')
from experiments.gfie_c0400_v1 import train as g       # baseline module (data, evaluate); its OUT is redirected below
from experiments.gaze_mixed400_best3d_v1 import run as r
from experiments.c0400_dirconf_v1.model import DCScorer
from cvgte.training import seed_everything,atomic_json
SEED=int(os.environ.get('SEED',42));TAG=os.environ.get('DC_TAG','dc')
OUT=g.ROOT/'outputs/c0400_dirconf_v1/gfie/runs'/TAG/f'seed{SEED}';OUT.mkdir(parents=True,exist_ok=True);g.OUT=OUT
CONF={k:v['c'] for k,v in json.load(open(g.ROOT/'outputs/c0400_dirconf_v1/gfie/confidence.json'))['confidence'].items()}
class Dataset(g.Dataset):
    def batch(s,indices,device):
        x,y,ids=super().batch(indices,device);x['direction_confidence']=torch.tensor([CONF[i] for i in ids],dtype=torch.float32,device=device);return x,y,ids
def build(seed):
    spec=r.VARIANTS['C0400'];args=dict(rounds=spec['rounds'],occlusion=spec['occlusion'],semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.,absolute=spec['absolute'],cone=spec['cone'])
    seed_everything(seed);return DCScorer(**args),args
if __name__=='__main__':
    torch.set_num_threads(4)
    tr=Dataset([x for x in g.ROWS if x['split']=='train']);va=Dataset([x for x in g.ROWS if x['split']=='val']);te=Dataset([x for x in g.ROWS if x['split']=='test'])
    model,args=build(SEED);seed_everything(SEED);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    best=float('inf');bad=0;hist=[];t0=time.time();MAXEP=int(os.environ.get('EPOCHS',30));PAT=int(os.environ.get('PATIENCE',5))
    with torch.no_grad():v0=r.run_epoch(model,va,va.usable_indices())
    hist.append(dict(epoch=0,val=v0));print('EPOCH0',json.dumps(v0),flush=True)
    for ep in range(1,MAXEP+1):
        order=np.random.default_rng(SEED+ep).permutation(len(tr.rows))
        trn=r.run_epoch(model,tr,order,opt)
        with torch.no_grad():val=r.run_epoch(model,va,va.usable_indices())
        dc=dict(width_alpha=[float(b.width_alpha) for b in model.blocks],emb_norm=float(model.confidence_embedding[2].weight.norm()))
        hist.append(dict(epoch=ep,train=trn,val=val,seconds=time.time()-t0,dc=dc));atomic_json(OUT/'history.json',hist)
        print('EPOCH',ep,'train %.3f val %.3f val3d %.1f'%(trn['loss'],val['loss'],val['distance_3d_cm']),json.dumps(dc),round(time.time()-t0),flush=True)
        if val['loss']<best:best=val['loss'];bad=0;torch.save(dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args),OUT/'best_loss.pt')
        else:
            bad+=1
            if bad>=PAT:break
        torch.save(dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args),OUT/'last.pt')
    model.load_state_dict(torch.load(OUT/'best_loss.pt',weights_only=False)['state_dict'])
    out=dict(model='C0400-DC',tag=TAG,seed=SEED,best_epoch=torch.load(OUT/'best_loss.pt',weights_only=False)['epoch'],val=g.evaluate(model,va,'val'),test=g.evaluate(model,te,'test'))
    atomic_json(OUT/'result.json',out);print(json.dumps(out,indent=1),flush=True)
