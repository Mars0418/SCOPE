"""MVGT 4F C0400 lambda_dir sweep, seed 42. env MVGT_LOSO_FOLD, LW_LAMBDA.
python -m experiments.c0400_lossweight_v1.worker_mvgt [run|smoke]"""
import os,sys,json,fcntl,inspect
import numpy as np,torch
from cvgte.training import atomic_json,file_hash,seed_everything
from experiments.gaze_mixed400_best3d_v1 import run as r
from . import inputs_mvgt as inp
from . import common as cm
r.inp=inp;r.OUT=inp.OUT;r.FOLDS=inp.FOLDS;r.VARIANTS=inp.VARIANTS;r.Dataset=inp.Dataset;r.supervision_labels=inp.supervision_labels
r.run_dir=lambda fold,variant,seed:inp.OUT/f'seed{seed}'/variant
LOSS=cm.make_loss(inp.W_BCE);r.loss=LOSS;r.run_epoch=cm.make_run_epoch(LOSS,inp.W_BCE);cm.patch_train()
SEED=42

def preflight():
    train=[x for x in inp.rows() if x['split']=='train'];labels=inp.supervision_labels(inp.FOLD,train)
    data=inp.Dataset(train,inp.FOLD,'C0400',labels);assert data.spec['direction_weight']==inp.LAM
    idx=data.usable_indices()[:8];x,y,ids=data.batch(idx,'cuda')
    model,_,_=r.build_model('C0400',SEED);model=model.cuda()
    with torch.no_grad():
        p=model(x);a,_=LOSS(p,y,x,1.);b,_=cm.ORIGINAL_LOSS(p,y,x,1.)
        assert torch.equal(a,b),'lambda=1 loss must equal original C0400 loss bitwise'
        before=float(LOSS(p,y,x,inp.LAM)[0])
    opt=torch.optim.Adam(model.parameters(),1e-4)
    for _ in range(8):
        opt.zero_grad();v=LOSS(model(x),y,x,inp.LAM)[0];assert torch.isfinite(v);v.backward()
        assert all(q.grad is None or torch.isfinite(q.grad).all() for q in model.parameters());opt.step()
    with torch.no_grad():after=float(LOSS(model(x),y,x,inp.LAM)[0])
    assert np.isfinite(before) and after<before,(before,after)
    return dict(status='passed',fold=inp.FOLD,lambda_dir=inp.LAM,before=before,after=after,samples=ids,loss_equals_original_at_lambda1=True)

def evaluate_bestloss(fold,variant,seed):
    src=inspect.getsource(r.evaluate)
    for a,b in [("out=d/'evaluation'","out=d/'evaluation_bestloss'"),("d/'best_3d.pt'","d/'best_loss.pt'"),
                ("expected=min(history,key=lambda h:h['val']['distance_3d_cm'])","expected=min(history,key=lambda h:h['val']['loss'])"),
                ("selected_checkpoint='best_3d.pt',checkpoint_metric=selection.METRIC","selected_checkpoint='best_loss.pt',checkpoint_metric='validation_total_loss'")]:
        assert src.count(a)==1,a;src=src.replace(a,b)
    src=src.replace("assert c['checkpoint_metric']==selection.METRIC","pass").replace("def evaluate(","def evaluate_bestloss_(")
    ns=dict(r.__dict__);exec(compile(src,'evaluate_bestloss','exec'),ns);ns['evaluate_bestloss_'](fold,variant,seed)

def smoke():
    """GPU smoke: preflight + new run_epoch train/val on 16 samples + patched train/eval sources compile."""
    rep=preflight()
    rows=inp.rows();tr=[x for x in rows if x['split']=='train'];va=[x for x in rows if x['split']=='val']
    td=inp.Dataset(tr,inp.FOLD,'C0400',inp.supervision_labels(inp.FOLD,tr));vd=inp.Dataset(va,inp.FOLD,'C0400',inp.supervision_labels(inp.FOLD,va))
    model,_,_=r.build_model('C0400',SEED);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    t=r.run_epoch(model,td,td.usable_indices()[:16],opt)
    with torch.no_grad():v=r.run_epoch(model,vd,vd.usable_indices()[:16])
    assert np.isfinite(t['loss']) and v['distance_3d_cm'] is not None and v['angle_deg_input_eye'] is not None
    assert r.train.__code__.co_filename=='lw_train'
    print('LW_SMOKE_MVGT',json.dumps(dict(preflight=rep,train=t,val=v)),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='smoke':smoke();sys.exit()
    inp.OUT.mkdir(parents=True,exist_ok=True)
    with (inp.OUT/'freeze.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);inp.freeze()
        if not (inp.OUT/'preflight.json').exists():
            rep=preflight();rep['protocol_sha256']=file_hash(inp.OUT/'protocol.json');atomic_json(inp.OUT/'preflight.json',rep)
    r.train(inp.FOLD,'C0400',SEED);r.evaluate(inp.FOLD,'C0400',SEED);evaluate_bestloss(inp.FOLD,'C0400',SEED)
    d=r.run_dir(inp.FOLD,'C0400',SEED);h=json.loads((d/'history.json').read_text())
    s=dict(fold=inp.FOLD,lambda_dir=inp.LAM,seed=SEED,epochs=len(h),val_kl_best_epoch=cm.val_kl_best_epoch(h),
        best_3d_epoch=min(h,key=lambda e:e['val']['distance_3d_cm'])['epoch'],best_loss_epoch=min(h,key=lambda e:e['val']['loss'])['epoch'])
    atomic_json(d/'selection_epochs.json',s);print('LW_DONE',json.dumps(s),flush=True)
