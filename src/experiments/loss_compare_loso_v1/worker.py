"""KL vs expected-distance on the frozen C0400 four-fold pipeline. One array task = (loss, fold, seed)."""
import os,sys,json,fcntl,inspect,textwrap
TASKS=[(l,f,s) for l in ['kl','ed'] for f in ['Commons','Kitchen','Lab','Shop'] for s in [42,43]]
if len(sys.argv)>1 and sys.argv[1]=='task':
    l,f,s=TASKS[int(os.environ['SLURM_ARRAY_TASK_ID'])];os.environ.update(LOSS_KIND=l,MVGT_LOSO_FOLD=f,TASK_SEED=str(s))
import numpy as np,torch
from torch.nn import functional as F
from cvgte.training import atomic_json,file_hash
from experiments.gaze_mixed400_best3d_v1 import run as r
from . import inputs as inp
r.inp=inp;r.OUT=inp.OUT;r.FOLDS=inp.FOLDS;r.VARIANTS=inp.VARIANTS;r.Dataset=inp.Dataset;r.supervision_labels=inp.supervision_labels
r.run_dir=lambda fold,variant,seed:inp.OUT/f'seed{seed}'/variant

def ed_loss(prediction,labels,cache,direction_weight):
    good=labels['common_localization'].bool()&labels['target_valid'].bool()
    d=torch.linalg.vector_norm(cache['query_xyz_m']-labels['target_xyz'][:,None],dim=-1)/cache['scene_scale_m'][:,None]
    p=prediction['log_probabilities'].exp()*cache['query_mask']
    each=(p*d).sum(-1);zero=prediction['log_probabilities'].sum()*0.
    ed=each[good].mean() if good.any() else zero
    gt=F.normalize(labels['target_xyz']-cache['eye_xyz'],dim=-1,eps=1e-8)
    directional=1-(prediction['auxiliary_direction']*gt).sum(-1).clamp(-1,1)
    direction=directional[good].mean() if good.any() else zero
    mask=labels['inout_valid'].bool()
    bce=F.binary_cross_entropy(prediction['inout_probability'][mask].clamp(1e-6,1-1e-6),labels['inout'][mask].float()) if mask.any() else zero
    # 'kl' key carries the spatial term so run_epoch's bookkeeping/selection loss = 10*ED+BCE+dir
    return 10*ed+bce+direction_weight*direction,dict(kl=ed.detach(),direction=direction.detach(),inout_bce=bce.detach(),
        spatial_samples=int(good.sum()),inout_views=int(mask.sum()),supervised_samples=int((good|mask.any(-1)).sum()))
if inp.LOSS=='ed':r.loss=ed_loss

def preflight():
    """Light check (recorded honestly): real batch, finite loss, finite grads, loss decreases over 8 steps."""
    train=[x for x in inp.rows() if x['split']=='train'];labels=inp.supervision_labels(inp.FOLD,train)
    data=inp.Dataset(train,inp.FOLD,'C0400',labels);idx=data.usable_indices()[:8];x,y,ids=data.batch(idx,'cuda')
    model,_,_=r.build_model('C0400',42);model=model.cuda();opt=torch.optim.Adam(model.parameters(),1e-4)
    with torch.no_grad():before=float(r.loss(model(x),y,x,1.)[0])
    for _ in range(8):
        opt.zero_grad();v=r.loss(model(x),y,x,1.)[0];v.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());opt.step()
    with torch.no_grad():after=float(r.loss(model(x),y,x,1.)[0])
    assert np.isfinite(before) and after<before
    atomic_json(inp.OUT/'preflight.json',dict(status='passed',loss=inp.LOSS,fold=inp.FOLD,before=before,after=after,samples=ids,protocol_sha256=file_hash(inp.OUT/'protocol.json')))

def evaluate_bestloss(fold,variant,seed):
    src=textwrap.dedent(inspect.getsource(r.evaluate))
    for a,b in [("out=d/'evaluation'","out=d/'evaluation_bestloss'"),("d/'best_3d.pt'","d/'best_loss.pt'"),
                ("expected=min(history,key=lambda h:h['val']['distance_3d_cm'])","expected=min(history,key=lambda h:h['val']['loss'])"),
                ("selected_checkpoint='best_3d.pt',checkpoint_metric=selection.METRIC","selected_checkpoint='best_loss.pt',checkpoint_metric='validation_total_loss'")]:
        assert src.count(a)==1,a;src=src.replace(a,b)
    src=src.replace('assert c[\'checkpoint_metric\']==selection.METRIC','pass').replace('def evaluate(','def evaluate_bestloss_(')
    ns=dict(r.__dict__);exec(compile(src,'evaluate_bestloss','exec'),ns);ns['evaluate_bestloss_'](fold,variant,seed)

if __name__=='__main__':
    torch.set_num_threads(2);inp.OUT.mkdir(parents=True,exist_ok=True)
    with (inp.BASE/f'freeze_{inp.LOSS}_{inp.FOLD}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);inp.freeze()
        if not (inp.OUT/'preflight.json').exists():preflight()
    seed=int(os.environ['TASK_SEED']);r.train(inp.FOLD,'C0400',seed);r.evaluate(inp.FOLD,'C0400',seed);evaluate_bestloss(inp.FOLD,'C0400',seed)
    print('LOSSCMP_DONE',inp.LOSS,inp.FOLD,seed,flush=True)
