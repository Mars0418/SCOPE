"""Aggregate region_recall_v1 per-sample results. MVGT: per-seed four-fold equal-weight mean, then seed mean."""
import json,numpy as np
from pathlib import Path
OUT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/region_recall_v1')
KEYS=['err','nearest_candidate','argmax_err','mass_within25']
def stats(rs,tag):
 e=np.array([r['err'] for r in rs]);s=dict(n=len(rs),mean=e.mean(),median=np.median(e),p90=np.percentile(e,90),gt1m=(e>100).mean()*100,
  nearest_mean=np.mean([r['nearest_candidate'] for r in rs]),cover25=np.mean([r['nearest_candidate']<=25 for r in rs])*100,
  mass25=np.mean([r['mass_within25'] for r in rs])*100,gt_region_mean=np.mean([r[tag+'_gt_region_mean_err'] for r in rs]))
 for k in [1,2,3,4,8]:
  s[f'R@{k}']=np.mean([r[f'{tag}_recall_contains@{k}'] for r in rs])*100
  s[f'O@{k}']=np.mean([r[f'{tag}_oracle_err@{k}'] for r in rs])
 big=[r for r in rs if r['err']>100]
 s['big_n']=len(big);s['big_R@4']=np.mean([r[f'{tag}_recall_contains@4'] for r in big])*100 if big else None
 s['big_O@4']=np.mean([r[f'{tag}_oracle_err@4'] for r in big]) if big else None
 return s
def load(d,f,s,sel):return [json.loads(l) for l in open(OUT/d/f/f'seed{s}'/sel/'per_sample.jsonl')]
res={}
for sel in ['best_loss','best_3d']:
 for tag in ['r25','r50']:
  for s in [42,43]:
   folds={f:stats(load('MVGT',f,s,sel),tag) for f in ['Commons','Kitchen','Lab','Shop']}
   macro={k:(np.mean([v[k] for v in folds.values()]) if all(v[k] is not None for v in folds.values()) else None) for k in folds['Commons']}
   res[(sel,tag,'MVGT',s)]=dict(folds=folds,macro=macro)
   res[(sel,tag,'GFIE',s)]=dict(macro=stats(load('GFIE','official',s,sel),tag))
cols=['mean','median','p90','gt1m','nearest_mean','cover25','mass25','R@1','R@2','R@4','R@8','O@1','O@4','gt_region_mean','big_R@4','big_O@4']
lines=['# 区域召回诊断（B0，冻结checkpoint，无训练）','','单位cm或%；R@K=前K个概率区域中有区域成员距真值≤25cm的比例；O@K=前K个区域均值中离真值最近者的误差（选对区域上界）；gt_region_mean=最接近真值区域的区域内重归一化均值误差；big_*=当前误差>1m样本。MVGT为每seed四折等权后对seed取平均。','']
for sel in ['best_loss','best_3d']:
 for tag in ['r25','r50']:
  lines+=[f'## {sel} · 区域半径{tag[1:]}cm','','| 数据集 | '+' | '.join(cols)+' |','|'+'---|'*(len(cols)+1)]
  for d in ['MVGT','GFIE']:
   m={k:np.mean([res[(sel,tag,d,s)]['macro'][k] for s in [42,43]]) for k in cols}
   lines.append(f'| {d} | '+' | '.join(f'{m[k]:.1f}' for k in cols)+' |')
  lines.append('')
  lines+=['MVGT分折（seed均值）','','| 折 | '+' | '.join(cols)+' |','|'+'---|'*(len(cols)+1)]
  for f in ['Commons','Kitchen','Lab','Shop']:
   m={k:np.mean([res[(sel,tag,'MVGT',s)]['folds'][f][k] for s in [42,43]]) for k in cols}
   lines.append(f'| {f} | '+' | '.join(f'{m[k]:.1f}' for k in cols)+' |')
  lines.append('')
(OUT/'summary.md').write_text('\n'.join(lines));print('\n'.join(lines))
