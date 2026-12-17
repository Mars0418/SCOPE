"""GFIE C0400 lambda_dir sweep (LW_EYE=dataset by default: dataset eye_X/Y/Z, new input cache). Identical to gfie_c0400_v1/train.py (11518: model, data, seed 42, Adam 1e-4, epoch order)
except: BCE weight explicitly 0 (GFIE has no valid in/out labels), lambda_dir from LW_LAMBDA, checkpoint/early stop rules below.
Selection: best_3d.pt = min validation 3D (primary); best_loss.pt = min validation total loss of this run; val-KL-min epoch logged.
Early stop: >=10 epochs without val-3D improvement AND >=10 epochs past best val loss; max 60 epochs.
python -m experiments.c0400_lossweight_v1.worker_gfie [run|smoke]"""
import os,sys,json,time,random
import numpy as np,torch
os.environ.setdefault('LOSS_KIND','kl');os.environ.setdefault('SEED','42')
from experiments.gfie_c0400_v1 import train as g        # baseline data/evaluate; g.OUT is redirected before every evaluate
from experiments.gfie_c0400_v1.common import input_path
from experiments.gaze_mixed400_best3d_v1 import run as r
from cvgte.training import seed_everything,atomic_json
from . import common as cm
LAM=float(os.environ['LW_LAMBDA']);SEED=42;W_BCE=0.;MAXEP=int(os.environ.get('EPOCHS',60));PAT=10
EYE=os.environ.get('LW_EYE','dataset');assert EYE in ('dataset','headbox')
if EYE=='dataset':
    # 2026-10-26 rule: GFIE uses the dataset eye (annotation eye_X/Y/Z). Inputs rebuilt by prepare_gfie_dataeye.py into a new cache.
    from . import prepare_gfie_dataeye as pe
    g.input_path=pe.input_path;input_path=pe.input_path
    _aud={x['sample_id']:x for x in g.read_jsonl(pe.BASE/'input_audit.jsonl')}
    ROWS=[x for x in json.load(open(g.BASE/'manifest.json')) if _aud.get(x['sample_id'],{}).get('usable')]
    OUT=pe.BASE/f'lam{LAM:g}'/f'seed{SEED}'
else:
    ROWS=g.ROWS;OUT=g.ROOT/'outputs/c0400_lossweight_v1/gfie'/f'lam{LAM:g}'/f'seed{SEED}'
LOSS=cm.make_loss(W_BCE);RUN=cm.make_run_epoch(LOSS,W_BCE)
class Dataset(g.Dataset):
    spec=dict(direction_weight=LAM)
M=None
def lit_angles(pred_path):
    """Literature angle. headbox mode: estimated eye->prediction vs annotated eye->target (14.87 for 11518).
    dataset mode: dataset eye->prediction vs dataset eye->target (the model's input eye is the dataset eye)."""
    global M
    if M is None:M={x['sample_id']:x for x in json.load(open(g.BASE/'manifest.json'))}
    u=lambda v:v/np.linalg.norm(v);out=[]
    for l in open(pred_path):
        p=json.loads(l);m=M[p['sample_id']];z=np.load(input_path(p['sample_id']))
        Eh=z['eye_xyz'].astype(float) if EYE=='headbox' else np.array(m['eye_cm'],float);Eg=np.array(m['eye_cm']);T=np.array(m['target_cm']);G=np.array(p['gaze_xyz'])
        out.append(float(np.degrees(np.arccos(np.clip(u(G-Eh)@u(T-Eg),-1,1)))))
    return dict(mean=float(np.mean(out)),median=float(np.median(out)),n=len(out))
def evaluate(model,ck,va,te):
    c=torch.load(OUT/ck,map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict'])
    d=OUT/('eval_'+ck.replace('.pt',''));d.mkdir(exist_ok=True);g.OUT=d
    res=dict(checkpoint=ck,epoch=c['epoch'],val=g.evaluate(model,va,'val'),test=g.evaluate(model,te,'test'))
    res['test']['literature_angle_deg']=lit_angles(d/'predictions_test.jsonl');res['val']['literature_angle_deg']=lit_angles(d/'predictions_val.jsonl')
    return res
def smoke():
    if EYE=='headbox':
        base=lit_angles(g.ROOT/'outputs/gfie_c0400_v1/runs/kl/seed42/predictions_test.jsonl');assert abs(base['mean']-14.87)<0.01,base
    else:base=None
    tr=Dataset([x for x in ROWS if x['split']=='train'][:16]);va=Dataset([x for x in ROWS if x['split']=='val'][:16])
    if EYE=='dataset':
        xb,_,ids=tr.batch(range(16),'cpu');E=np.array([[float(v) for v in next(r for r in ROWS if r['sample_id']==i)['eye_cm']] for i in ids],np.float32)
        assert np.allclose(xb['eye_xyz'].numpy(),E,atol=1e-3),'input eye must be the dataset eye'
    model,_,_=r.build_model('C0400',SEED);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    x,y,_=tr.batch(range(8),'cuda')
    with torch.no_grad():
        p=model(x);a,_=cm.make_loss(1.)(p,y,x,1.);b,_=cm.ORIGINAL_LOSS(p,y,x,1.);c,_=LOSS(p,y,x,1.)
        assert torch.equal(a,b) and torch.equal(a,c),'GFIE: BCE is identically 0, so w_bce=0 must equal original'
    t=RUN(model,tr,np.arange(16),opt)
    with torch.no_grad():v=RUN(model,va,np.arange(16))
    assert t['inout_views']==0 and np.isfinite(t['loss']) and v['angle_deg_input_eye'] is not None
    print('LW_SMOKE_GFIE',json.dumps(dict(baseline_literature_angle=base,train=t,val=v)),flush=True)
def main():
    torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'result.json').exists():print('already complete');return
    tr=Dataset([x for x in ROWS if x['split']=='train']);va=Dataset([x for x in ROWS if x['split']=='val']);te=Dataset([x for x in ROWS if x['split']=='test'])
    model,args,_=r.build_model('C0400',SEED);seed_everything(SEED);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    best3=float('inf');bestl=float('inf');bestl_ep=0;bad=0;hist=[];first=1;t0=time.time()
    atomic_json(OUT/'config.json',dict(lambda_dir=LAM,w_kl=cm.W_KL,w_bce=W_BCE,seed=SEED,max_epochs=MAXEP,patience=PAT,model_arguments=args,
        base='gfie_c0400_v1/train.py (job 11518)',eye=EYE,samples=dict(train=len(tr.rows),val=len(va.rows),test=len(te.rows)),early_stop='>=10 epochs w/o val-3D improvement AND >=10 epochs past best val loss'))
    if (OUT/'last.pt').exists():
        c=torch.load(OUT/'last.pt',map_location='cpu',weights_only=False);model.load_state_dict(c['state_dict']);opt.load_state_dict(c['optimizer'])
        first=c['epoch']+1;best3,bestl,bestl_ep,bad,hist=c['best3'],c['bestl'],c['bestl_ep'],c['bad'],c['history']
        torch.set_rng_state(c['rng_cpu']);torch.cuda.set_rng_state_all(c['rng_cuda']);np.random.set_state(c['rng_numpy']);random.setstate(c['rng_python'])
    else:
        with torch.no_grad():v0=RUN(model,va,va.usable_indices())
        hist.append(dict(epoch=0,val=v0));print('EPOCH0',json.dumps(v0),flush=True)
    for ep in range(first,MAXEP+1):
        if bad>=PAT and ep-1-bestl_ep>=PAT:break
        order=np.random.default_rng(SEED+ep).permutation(len(tr.rows))
        trn=RUN(model,tr,order,opt)
        with torch.no_grad():val=RUN(model,va,va.usable_indices())
        hist.append(dict(epoch=ep,train=trn,val=val,seconds=time.time()-t0))
        info=dict(state_dict=model.state_dict(),epoch=ep,model_arguments=args,lambda_dir=LAM,val_loss=val['loss'],val_distance_3d_cm=val['distance_3d_cm'])
        if val['distance_3d_cm']<best3:best3=val['distance_3d_cm'];bad=0;torch.save(info,OUT/'best_3d.pt.tmp');(OUT/'best_3d.pt.tmp').replace(OUT/'best_3d.pt')
        else:bad+=1
        if val['loss']<bestl:bestl=val['loss'];bestl_ep=ep;torch.save(info,OUT/'best_loss.pt.tmp');(OUT/'best_loss.pt.tmp').replace(OUT/'best_loss.pt')
        torch.save(dict(info,optimizer=opt.state_dict(),best3=best3,bestl=bestl,bestl_ep=bestl_ep,bad=bad,history=hist,
            rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_numpy=np.random.get_state(),rng_python=random.getstate()),OUT/'last.pt.tmp')
        (OUT/'last.pt.tmp').replace(OUT/'last.pt');atomic_json(OUT/'history.json',hist)
        print('EPOCH',ep,'train %.3f val %.3f kl %.3f dir %.4f val3d %.2f ang %.2f'%(trn['loss'],val['loss'],val['kl'],val['direction'],val['distance_3d_cm'],val['angle_deg_input_eye']),round(time.time()-t0),flush=True)
    out=dict(lambda_dir=LAM,seed=SEED,eye=EYE,epochs=len(hist)-1,val_kl_best_epoch=cm.val_kl_best_epoch(hist),
        best_3d=evaluate(model,'best_3d.pt',va,te),best_loss=evaluate(model,'best_loss.pt',va,te))
    atomic_json(OUT/'result.json',out);print('LW_DONE',json.dumps(out),flush=True)
if __name__=='__main__':
    smoke() if sys.argv[1:]==['smoke'] else main()
