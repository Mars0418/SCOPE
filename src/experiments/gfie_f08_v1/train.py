"""F08 on GFIE (plan A): PersonViewScorer + 3D-KL (sigma=0.05*S, 10*KL + in/out BCE, BCE is 0 on GFIE).
Reuses the GFIE C0400 inputs unchanged (eye, GaT/W1 direction, SigLIP2 18x32, WSE400 angular candidates, depth),
same usable filter and splits as job 11518. Selection: validation loss (best_loss.pt, primary); best_3d.pt also saved.
Env: SEED (42), EPOCHS (30), PATIENCE (5), TAG (main), DEVICE (cuda), SMOKE=N (N train batches, N val batches, no test)."""
import os,sys,json,time,random
import numpy as np,torch
from torch.nn import functional as F
sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from experiments.gfie_c0400_v1.common import *          # BASE=outputs/gfie_c0400_v1 (read-only inputs), RT6, KR, paths
from cvgte import factorial_train as ft
from cvgte.model_w7_person_view import PersonViewScorer
from cvgte.w6_supervision import target_3d
from cvgte.training import seed_everything,atomic_json,read_jsonl

SEED=int(os.environ.get('SEED',42));TAG=os.environ.get('TAG','main');DEV=os.environ.get('DEVICE','cuda')
SMOKE=int(os.environ.get('SMOKE',0));MAXEP=int(os.environ.get('EPOCHS',30));PAT=int(os.environ.get('PATIENCE',5))
OUTROOT=ROOT/'outputs/gfie_f08_v1'
OUT=OUTROOT/('smoke' if SMOKE else 'runs')/TAG/f'seed{SEED}';OUT.mkdir(parents=True,exist_ok=True)
REF=BASE/'runs/kl/seed42/predictions_test.jsonl'        # 11518 per-sample predictions for pairing
ARGS=dict(semantic_dim=1152,dimension=128,heads=4,gate_gamma=10.)
AUD={x['sample_id']:x for x in read_jsonl(BASE/'input_audit.jsonl')}
MAN=json.load(open(BASE/'manifest.json'));MBY={r['sample_id']:r for r in MAN}
ROWS=[x for x in MAN if AUD.get(x['sample_id'],{}).get('usable')]
LAB={x['sample_id']:x for s in ['train','val','test'] for x in read_jsonl(BASE/f'labels_{s}.jsonl')}
CK=('local_frame','head_uv','head_point_valid','head_valid','head_metadata')

class Dataset:
    def __init__(s,rows):s.rows=rows
    def batch(s,indices,device):
        items=[];chosen=[s.rows[int(i)] for i in indices];RT=RT6()
        for row in chosen:
            z=np.load(input_path(row['sample_id']));f=np.load(feat_path(row['sample_id']))
            dm=np.zeros((6,RH,RW),np.float32);dm[0]=z['depth0'].astype(np.float32)
            sem=np.zeros((6,)+f['semantic'].shape,np.float32);sem[0]=f['semantic']
            x=dict(K=np.repeat(KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([RH,RW],(6,1)).astype(np.float32),
                   depth_m=dm,depth_valid=dm>0,eye_xyz=z['eye_xyz'],scene_scale_m=z['scene_scale_m'],direction_world=z['direction_world'],
                   semantic=sem,query_xyz_m=z['points'],query_mask=z['mask'])
            x.update({k:z[k] for k in CK});items.append(x)
        n=max(len(x['query_mask']) for x in items)
        for x in items:
            m=len(x['query_mask']);x['query_xyz_m']=np.pad(x['query_xyz_m'],((0,n-m),(0,0)));x['query_mask']=np.pad(x['query_mask'],(0,n-m))
        x={k:torch.from_numpy(np.stack([a[k] for a in items])).to(device) for k in items[0]}
        x.pop('depth_m');x.pop('depth_valid')                      # PV scorer reads no depth (as in F08)
        lab=[ft.label_arrays(LAB[c['sample_id']]) for c in chosen]
        y={k:torch.from_numpy(np.stack([a[k] for a in lab])).to(device) for k in lab[0]}
        return x,y,[c['sample_id'] for c in chosen]

def loss(p,y,x):
    # 3D eligibility as C0400-GFIE (common_localization & target_valid); F08's extra 2D-feasibility mask is moot on GFIE (all GT in frame).
    q,good=target_3d(x['query_xyz_m'],x['query_mask'],y['target_xyz'],y['common_localization'].bool()&y['target_valid'].bool(),x['scene_scale_m'],.05)
    each=(q*(q.clamp_min(1e-30).log()-p['log_probabilities'])).sum(-1)
    zero=p['log_probabilities'].sum()*0.
    kl=each[good].mean() if good.any() else zero
    mask=y['inout_valid'].bool()                               # all False on GFIE -> BCE = 0, path kept
    bce=F.binary_cross_entropy(p['inout_probability'][mask].clamp(1e-6,1-1e-6),y['inout'][mask].float()) if mask.any() else zero
    return 10*kl+bce,dict(kl=float(kl.detach()),bce=float(bce.detach()),ns=int(good.sum()),nv=int(mask.sum()))

def run_epoch(model,data,order,opt=None,limit=None):
    model.train(opt is not None);T=dict(kl=0.,bce=0.,ns=0,nv=0,samples=0);d3=[];t=time.time()
    starts=list(range(0,len(order),8))[:limit]
    for b,s0 in enumerate(starts):
        x,y,_=data.batch(order[s0:s0+8],DEV)
        with torch.set_grad_enabled(opt is not None):
            p=model(x);v,d=loss(p,y,x)
            if not torch.isfinite(v):raise RuntimeError('nonfinite loss')
            if opt is not None:
                opt.zero_grad(set_to_none=True);v.backward()
                if any(q.grad is not None and not torch.isfinite(q.grad).all() for q in model.parameters()):raise RuntimeError('nonfinite grad')
                opt.step()
        if opt is None:d3.extend(torch.linalg.vector_norm(p['gaze_xyz_m']-y['target_xyz'],dim=-1)[y['target_valid'].bool()].cpu().tolist())
        T['kl']+=d['kl']*d['ns'];T['bce']+=d['bce']*d['nv'];T['ns']+=d['ns'];T['nv']+=d['nv'];T['samples']+=len(order[s0:s0+8])
        if SMOKE and opt is not None:print('SMOKE_BATCH',b,'loss %.4f'%float(v),flush=True)
    T['kl']/=max(T['ns'],1);T['bce']/=max(T['nv'],1);T['loss']=10*T['kl']+T['bce'];T['seconds']=time.time()-t
    if opt is None:T['distance_3d_cm']=float(np.mean(d3)) if d3 else None
    return T

u=lambda v:v/np.linalg.norm(v)
ang=lambda a,b:float(np.degrees(np.arccos(np.clip(u(a)@u(b),-1,1))))
BINS=[(0,10,'0-10'),(10,20,'10-20'),(20,30,'20-30'),(30,999,'>30')]

def evaluate(model,data,name):
    """Same measures as 11518 + c0400_dirconf_v1/analyze.py: init = GaT direction vs annotated eye->target;
    literature final = estimated eye->prediction vs annotated eye->target."""
    model.eval();res=[]
    with torch.no_grad():
        for i in range(0,len(data.rows),16):
            idx=np.arange(i,min(i+16,len(data.rows)));x,y,ids=data.batch(idx,DEV);G=model(x)['gaze_xyz_m'].cpu().numpy()
            for k,sid in enumerate(ids):
                m=MBY[sid];Eh=x['eye_xyz'][k].cpu().numpy().astype(float);d=x['direction_world'][k].cpu().numpy().astype(float)
                Eg=np.array(m['eye_cm']);T=np.array(m['target_cm']);g=G[k].astype(float)
                res.append(dict(sample_id=sid,err_cm=float(np.linalg.norm(g-T)),init_dir_deg=ang(d,T-Eg),lit_dir_deg=ang(g-Eh,T-Eg),
                    gt_eye_dir_deg=ang(g-Eg,T-Eg),est_eye_dir_deg=ang(g-Eh,T-Eh),gaze_xyz=g.tolist()))
    with open(OUT/f'predictions_{name}.jsonl','w') as f:
        for q in res:f.write(json.dumps(q)+'\n')
    e=np.array([q['err_cm'] for q in res]);a0=np.array([q['init_dir_deg'] for q in res]);a1=np.array([q['lit_dir_deg'] for q in res])
    s=dict(n=len(e),mean_cm=float(e.mean()),median_cm=float(np.median(e)),within25=float((e<25).mean()),within50=float((e<50).mean()),
        over100=float((e>100).mean()),init_dir_deg=float(a0.mean()),lit_dir_deg=float(a1.mean()),lit_dir_median=float(np.median(a1)),
        gt_eye_dir_deg=float(np.mean([q['gt_eye_dir_deg'] for q in res])),est_eye_dir_deg=float(np.mean([q['est_eye_dir_deg'] for q in res])))
    s['groups']={n:dict(n=int(((a0>=lo)&(a0<hi)).sum()),init=float(a0[(a0>=lo)&(a0<hi)].mean()),final=float(a1[(a0>=lo)&(a0<hi)].mean()),
        err_cm=float(e[(a0>=lo)&(a0<hi)].mean())) for lo,hi,n in BINS if ((a0>=lo)&(a0<hi)).any()}
    if name.startswith('test') and REF.exists():
        from scipy.stats import wilcoxon
        ref={json.loads(l)['sample_id']:json.loads(l) for l in open(REF)}
        ids=[q['sample_id'] for q in res if q['sample_id'] in ref]
        if len(ids)==len(res)==len(ref):
            dd=np.array([q['err_cm'] for q in res])-np.array([ref[i]['err_cm'] for i in ids])
            s['paired_vs_11518']=dict(n=len(dd),mean_diff_cm=float(dd.mean()),median_diff_cm=float(np.median(dd)),better_frac=float((dd<0).mean()),
                wilcoxon_p=float(wilcoxon(dd).pvalue))
        else:s['paired_vs_11518']=dict(error='sample sets differ',n_res=len(res),n_ref=len(ref))
    return s

if __name__=='__main__':
    torch.set_num_threads(4)
    tr=Dataset([x for x in ROWS if x['split']=='train']);va=Dataset([x for x in ROWS if x['split']=='val']);te=Dataset([x for x in ROWS if x['split']=='test'])
    assert (len(tr.rows),len(va.rows),len(te.rows))==(14797,3143,3139),(len(tr.rows),len(va.rows),len(te.rows))
    seed_everything(SEED);model=PersonViewScorer(**ARGS).to(DEV);opt=torch.optim.Adam(model.parameters(),1e-4)
    if DEV=='cuda':torch.cuda.reset_peak_memory_stats()
    cfg=dict(experiment='F08 on GFIE, plan A',seed=SEED,model='PersonViewScorer',model_arguments=ARGS,loss='10*KL(q3d sigma=.05*S)+BCE(inout_valid; all False on GFIE)',
        inputs=str(BASE),candidates='WSE400 angular density (C0400-GFIE)',splits=dict(train=len(tr.rows),val=len(va.rows),test=len(te.rows)),
        optimizer=dict(name='Adam',lr=1e-4,batch_size=8,max_epochs=MAXEP,patience=PAT,early_stop='val loss'),selection='best_loss.pt (primary), best_3d.pt (secondary)',smoke=SMOKE)
    atomic_json(OUT/'config.json',cfg)
    lim=SMOKE or None
    with torch.no_grad():v0=run_epoch(model,va,np.arange(len(va.rows)),limit=lim)
    hist=[dict(epoch=0,val=v0)];print('EPOCH0',json.dumps(v0),flush=True)
    best=float('inf');best3=float('inf');bad=0;t0=time.time()
    for ep in range(1,(1 if SMOKE else MAXEP)+1):
        order=np.random.default_rng(SEED+ep).permutation(len(tr.rows))
        trn=run_epoch(model,tr,order,opt,limit=lim)
        with torch.no_grad():val=run_epoch(model,va,np.arange(len(va.rows)),limit=lim)
        mem=torch.cuda.max_memory_allocated()/1e9 if DEV=='cuda' else None
        hist.append(dict(epoch=ep,train=trn,val=val,seconds=time.time()-t0,peak_gpu_gb=mem));atomic_json(OUT/'history.json',hist)
        print('EPOCH',ep,'train %.3f val %.3f val3d %.1f'%(trn['loss'],val['loss'],val['distance_3d_cm']),'sec %.0f'%(time.time()-t0),'gpu_gb',mem,flush=True)
        info=dict(state_dict=model.state_dict(),epoch=ep,model_arguments=ARGS,val_loss=val['loss'],val_distance_3d_cm=val['distance_3d_cm'])
        if val['distance_3d_cm']<best3:best3=val['distance_3d_cm'];torch.save(info,OUT/'best_3d.pt')
        if val['loss']<best:best=val['loss'];bad=0;torch.save(info,OUT/'best_loss.pt')
        else:
            bad+=1
            if bad>=PAT:break
        torch.save(dict(info,optimizer=opt.state_dict()),OUT/'last.pt')
    if SMOKE:
        print('SMOKE_EVAL',json.dumps(evaluate(model,Dataset(te.rows[:32]),'test_smoke')),flush=True);print('SMOKE_DONE',flush=True);sys.exit(0)
    out=dict(seed=SEED,tag=TAG)
    for key,ck in [('best_loss','best_loss.pt'),('best_3d','best_3d.pt')]:
        c=torch.load(OUT/ck,weights_only=False);model.load_state_dict(c['state_dict'])
        sfx='' if key=='best_loss' else '_best3d'
        out[key]=dict(epoch=c['epoch'],val=evaluate(model,va,'val'+sfx),test=evaluate(model,te,'test'+sfx))
    atomic_json(OUT/'result.json',out);print(json.dumps(out,indent=1),flush=True)
