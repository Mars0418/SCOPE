"""KL (historical C0400, gaze_visibility_count_v1) vs expected-distance (loss_compare_loso_v1/ed). Read-only."""
import json,collections,numpy as np
from scipy.stats import wilcoxon,spearmanr
O='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs';FOLDS=['Commons','Kitchen','Lab','Shop'];SEEDS=[42,43]
import sys;sys.path.insert(0,'/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/src')
from cvgte import factorial_train as ft
from cvgte.training import read_jsonl
L={r['sample_id']:r for r in read_jsonl(ft.ds.V2/'evaluation_only.jsonl')}
u=lambda v:v/np.linalg.norm(v)
def run_dir(kind,f,s):return f'{O}/gaze_visibility_count_v1/{f}/seed{s}/C0400' if kind=='KL' else f'{O}/loss_compare_loso_v1/ed/{f}/seed{s}/C0400'
def preds(kind,f,s,ev):
    out={}
    for l in open(f'{run_dir(kind,f,s)}/{ev}/predictions_global_mean.jsonl'):
        p=json.loads(l)
        if p.get('status')!='predicted' or p.get('distance_3d') is None:continue
        T=np.array(L[p['sample_id']]['target_3d']['xyz_m']);E=np.array(p['estimated_eye_xyz']);G=np.array(p['gaze_xyz'])
        out[p['sample_id']]=dict(err=p['distance_3d'],ang=float(np.degrees(np.arccos(np.clip(u(G-E)@u(T-E),-1,1)))))
    return out
def stats(P):
    e=np.array([v['err'] for v in P.values()]);a=np.array([v['ang'] for v in P.values()])
    return dict(mean=e.mean(),median=np.median(e),hit25=(e<25).mean(),hit50=(e<50).mean(),fail100=(e>100).mean(),ang=a.mean())
cfg={'KL':('KL','evaluation'),'ED_loss':('ED','evaluation_bestloss'),'ED_3d':('ED','evaluation')}
R={k:{(f,s):preds(kind,f,s,ev) for f in FOLDS for s in SEEDS} for k,(kind,ev) in cfg.items()}
lines=[];P=lambda *x:(print(*x),lines.append(' '.join(str(y) for y in x)))
keys=['mean','median','hit25','hit50','fail100','ang']
P('## 汇总（先每 seed 四场景等权，再双 seed 均值±标准差）')
P('| 配置 | 3D 均值 cm | 中位 cm | <25 cm | <50 cm | >1 m | 方向误差° |');P('|---|---:|---:|---:|---:|---:|---:|')
summary={}
for k in cfg:
    per_seed={m:[np.mean([stats(R[k][(f,s)])[m] for f in FOLDS]) for s in SEEDS] for m in keys};summary[k]=per_seed
    fmt=lambda m,pct=False:(f"{100*np.mean(per_seed[m]):.1f}% ± {100*np.std(per_seed[m]):.1f}" if pct else f"{np.mean(per_seed[m]):.2f} ± {np.std(per_seed[m]):.2f}")
    P(f"| {k} | {fmt('mean')} | {fmt('median')} | {fmt('hit25',1)} | {fmt('hit50',1)} | {fmt('fail100',1)} | {fmt('ang')} |")
P('');P('## 分场景（双 seed 平均）');P('| 场景 | KL 均值 | ED(loss) 均值 | KL 中位 | ED 中位 | KL >1m | ED >1m | KL 方向° | ED 方向° |');P('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for f in FOLDS:
    a={k:{m:np.mean([stats(R[k][(f,s)])[m] for s in SEEDS]) for m in keys} for k in ['KL','ED_loss']}
    P(f"| {f} | {a['KL']['mean']:.1f} | {a['ED_loss']['mean']:.1f} | {a['KL']['median']:.1f} | {a['ED_loss']['median']:.1f} | {100*a['KL']['fail100']:.1f}% | {100*a['ED_loss']['fail100']:.1f}% | {a['KL']['ang']:.2f} | {a['ED_loss']['ang']:.2f} |")
P('');P('## 按样本配对（ED(loss) − KL，同一 sample 同一 seed）')
d=[];per_scene=collections.defaultdict(list)
for f in FOLDS:
    for s in SEEDS:
        A,B=R['KL'][(f,s)],R['ED_loss'][(f,s)]
        for sid in set(A)&set(B):d.append(B[sid]['err']-A[sid]['err']);per_scene[f].append(B[sid]['err']-A[sid]['err'])
d=np.array(d);w=wilcoxon(d)
P(f"配对数 {len(d)}；平均差 {d.mean():+.2f} cm，中位差 {np.median(d):+.2f} cm；ED 更好比例 {100*(d<0).mean():.1f}%；Wilcoxon p={w.pvalue:.2e}")
for f in FOLDS:
    x=np.array(per_scene[f]);P(f"- {f}: 平均差 {x.mean():+.2f}，中位差 {np.median(x):+.2f}，ED 更好 {100*(x<0).mean():.0f}%，p={wilcoxon(x).pvalue:.1e}")
P('');P('## 之前五类大失败（KL 误差>1 m，按 KL 下的分类）在 ED 下的变化')
T=[json.loads(l) for l in open(f'{O}/failure_taxonomy_v1/per_sample.jsonl')]
by=collections.defaultdict(list)
for t in T:
    if t['err']<=100:continue
    e=R['ED_loss'][(t['fold'],t['seed'])].get(t['sid'])
    if e:by[t['label']].append((t['err'],e['err']))
P('| 类别 | 例数 | KL 均值 | ED 均值 | ED 降到 <50 cm | ED 仍 >1 m |');P('|---|---:|---:|---:|---:|---:|')
allp=[]
for k,v in sorted(by.items(),key=lambda x:-len(x[1])):
    a=np.array(v);allp+=v;P(f"| {k} | {len(a)} | {a[:,0].mean():.0f} | {a[:,1].mean():.0f} | {100*(a[:,1]<50).mean():.0f}% | {100*(a[:,1]>100).mean():.0f}% |")
a=np.array(allp);P(f"| 合计 | {len(a)} | {a[:,0].mean():.0f} | {a[:,1].mean():.0f} | {100*(a[:,1]<50).mean():.0f}% | {100*(a[:,1]>100).mean():.0f}% |")
newfail=sum(1 for f in FOLDS for s in SEEDS for sid,v in R['ED_loss'][(f,s)].items() if v['err']>100 and R['KL'][(f,s)].get(sid,{}).get('err',0)<=100)
P(f"反向：KL ≤1 m 但 ED >1 m 的新增大失败 {newfail} 例")
P('');P('## 验证 loss 与验证 3D 是否一致（每次训练）')
P('| 损失 | 最低 loss 轮 vs 最低 3D 轮（中位差） | 逐轮 Spearman(val loss, val 3D) 中位 |');P('|---|---:|---:|')
for kind in ['KL','ED']:
    gaps=[];rhos=[];miss=0
    for f in FOLDS:
        for s in SEEDS:
            h=json.load(open(f'{run_dir(kind,f,s)}/history.json'));h=[x for x in h if x.get('epoch',0)>=1]
            v3=[x['val'].get('distance_3d_cm') for x in h]
            if any(v is None for v in v3):miss+=1;continue
            vl=[x['val']['loss'] for x in h];gaps.append(abs(int(np.argmin(vl))-int(np.argmin(v3))));rhos.append(spearmanr(vl,v3).correlation)
    P(f"| {kind} | {np.median(gaps) if gaps else 'n/a'}（{len(gaps)} 次） | {np.median(rhos) if rhos else float('nan'):.2f} |"+(f" 缺 3D 记录 {miss} 次" if miss else ''))
json.dump({k:{m:list(map(float,v)) for m,v in s.items()} for k,s in summary.items()},open(f'{O}/loss_compare_loso_v1/summary_kl_vs_ed.json','w'),indent=1)
open(f'{O}/loss_compare_loso_v1/analysis.md','w').write('\n'.join(lines))
