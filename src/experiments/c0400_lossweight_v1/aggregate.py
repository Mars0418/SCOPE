"""Read-only summary of the C0400 lambda_dir sweep (+ lambda=1 references). Writes outputs/c0400_lossweight_v1/summary.json."""
import json,numpy as np
from pathlib import Path
O=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs');B=O/'c0400_lossweight_v1'
FOLDS=['Commons','Kitchen','Lab','Shop']
def met(p):
    if not p.exists():return None
    m=json.loads(p.read_text());g=m['metrics']['global_mean']
    return dict(epoch=m['epoch'],d3=g['distance_3d']['mean'],d3_median=g['distance_3d'].get('median'),angle=g['angle_degrees_using_evaluation_gt_eye']['mean'],ap=g.get('inout_ap'))
def hist_info(p):
    if not p.exists():return {}
    h=[e for e in json.loads(p.read_text()) if 'train' in e]
    return dict(epochs=len(h),val_kl_best_epoch=min(h,key=lambda e:e['val']['kl'])['epoch'],
        best_3d_epoch=min(h,key=lambda e:e['val']['distance_3d_cm'])['epoch'] if h[0]['val'].get('distance_3d_cm') is not None else None,
        best_loss_epoch=min(h,key=lambda e:e['val']['loss'])['epoch'],
        val_best3d=min(e['val']['distance_3d_cm'] for e in h) if h[0]['val'].get('distance_3d_cm') is not None else None,
        last_train=dict(kl=h[-1]['train']['kl'],bce=h[-1]['train']['inout_bce'],dir=h[-1]['train']['direction']))
out=dict(mvgt={},gfie={})
for lam in [10,30,100]:
    rows={}
    for f in FOLDS:
        d=B/'mvgt'/f'lam{lam}'/f/'seed42'/'C0400'
        rows[f]=dict(best_3d=met(d/'evaluation/metrics.json'),best_loss=met(d/'evaluation_bestloss/metrics.json'),**hist_info(d/'history.json'))
    out['mvgt'][f'lam{lam}']=rows
# lambda=1 references: historical C0400 (loss selection) and loss_compare KL (same new pipeline; best_3d)
ref={}
for f in FOLDS:
    h=O/'gaze_visibility_count_v1'/f/'seed42'/'C0400';lc=O/'loss_compare_loso_v1/kl'/f/'seed42'/'C0400'
    ref[f]=dict(best_loss=met(h/'evaluation/metrics.json'),best_3d=met(lc/'evaluation/metrics.json'),**hist_info(lc/'history.json' if (lc/'history.json').exists() else h/'history.json'))
out['mvgt']['lam1_reference']=ref
def agg(rows,key,field):
    v=[rows[f][key][field] for f in FOLDS if rows[f].get(key)]
    return dict(n=len(v),mean=float(np.mean(v)) if v else None,std=float(np.std(v)) if v else None)
out['mvgt_summary']={k:{key:{fld:agg(rows,key,fld) for fld in ['d3','angle']} for key in ['best_3d','best_loss']} for k,rows in out['mvgt'].items()}
for lam in [1,3,10,30]:
    p=B/'gfie_dataeye'/f'lam{lam}'/'seed42'/'result.json'   # dataset eye (2026-10-26 rule); head-box-eye runs 12657-12659 were cancelled
    if p.exists():
        r=json.loads(p.read_text())
        out['gfie'][f'lam{lam}']=dict(epochs=r['epochs'],val_kl_best_epoch=r['val_kl_best_epoch'],**{k:dict(epoch=r[k]['epoch'],d3=r[k]['test']['mean_cm'],d3_median=r[k]['test']['median_cm'],
            angle_lit=r[k]['test']['literature_angle_deg']['mean'],within25=r[k]['test']['within25'],within50=r[k]['test']['within50'],val_d3=r[k]['val']['mean_cm']) for k in ['best_3d','best_loss']})
(B/'summary.json').write_text(json.dumps(out,indent=1))
for k,v in out['mvgt_summary'].items():
    print(k,{a:{f:(None if b[f]['mean'] is None else '%.2f±%.2f(n%d)'%(b[f]['mean'],b[f]['std'],b[f]['n'])) for f in b} for a,b in v.items()})
for k,rows in out['mvgt'].items():
    for f in FOLDS:
        r=rows[f];s=lambda x:'-' if not x else '%.2f/%.2f@%d'%(x['d3'],x['angle'],x['epoch'])
        print(k,f,'3Dsel',s(r.get('best_3d')),'Lsel',s(r.get('best_loss')),'valKLep',r.get('val_kl_best_epoch'),'ep',r.get('epochs'))
for k,v in out['gfie'].items():print('gfie',k,json.dumps(v))
