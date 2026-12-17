import json,datetime,subprocess
from collections import Counter
from common import *
labels={r['sample_id']:r for r in readl(ROOT/'outputs/mvgt_preprocessed_full_v2/evaluation_only.jsonl')}
records=[];coverage={}
for fold in FOLDS:
 p=OUT/'runs'/fold
 completed=json.loads((p/'completed.json').read_text())
 assert completed['status']=='complete' and completed['predictions_sha256']==sha(p/'predictions.jsonl')
 assert completed['protocol_sha256']==sha(OUT/'protocol.json')
 predicted={r['sample_id']:r for r in readl(p/'predictions.jsonl')}
 inp={r['sample_id']:r for r in readl(OUT/'inputs'/f'{fold}.jsonl')}
 assert set(predicted)==set(inp)
 mv={s:{r['sid']:r for r in readl(ROOT/'outputs/mv_direction_fusion_v1/runs'/fold/'geo'/f'seed{s}'/'predictions.jsonl')} for s in [42,43]}
 coverage[fold]=dict(requested=len(inp),predicted=sum(r['status']=='ok' for r in predicted.values()),missing_view_reasons=dict(Counter(v['status'] for r in predicted.values() for v in r['views'] if v['status']!='ok')))
 for sid,x in inp.items():
  pr=predicted[sid];lab=labels[sid]
  for eye_name in ['E_ref','E_input']:
   eye=lab.get('eye_3d',{}) if eye_name=='E_ref' else dict(valid=True,xyz_m=x['eye_input'])
   target=lab.get('target_3d',{})
   if not eye.get('valid') or not target.get('valid'):continue
   if pr['status']!='ok':continue
   gt=unit(np.array(target['xyz_m'])-eye['xyz_m'])
   methods=dict(GAFA_static_W1=pr['gafa_w1'],GAFA_static_equal=pr['gafa_equal'],GaT_W1=x['w1_world'],MVDir_seed42=mv[42][sid]['dir_world'],MVDir_seed43=mv[43][sid]['dir_world'])
   for method,d in methods.items():records.append(dict(sample_id=sid,fold=fold,eye=eye_name,method=method,angle_deg=angle(d,gt)))
writel(OUT/'paired_angles.jsonl',records)
table=[]
for eye in ['E_ref','E_input']:
 for method in ['GAFA_static_W1','GAFA_static_equal','GaT_W1','MVDir_seed42','MVDir_seed43']:
  per_fold={f:[r['angle_deg'] for r in records if r['eye']==eye and r['method']==method and r['fold']==f] for f in FOLDS}
  assert all(per_fold.values()),(eye,method,'empty fold')
  arr=sum(per_fold.values(),[])
  table.append(dict(eye=eye,method=method,n=len(arr),counts={f:len(v) for f,v in per_fold.items()},per_fold={f:float(np.mean(v)) for f,v in per_fold.items()},macro_deg=float(np.mean([np.mean(v) for v in per_fold.values()])),micro_deg=float(np.mean(arr)),median_deg=float(np.median(arr))))
for eye in ['E_ref','E_input']:
 rows=[r for r in table if r['eye']==eye and r['method'].startswith('MVDir_seed')]
 table.append(dict(eye=eye,method='MVDir_2seed_mean',n=rows[0]['n'],counts=rows[0]['counts'],macro_deg=float(np.mean([r['macro_deg'] for r in rows])),macro_seed_std=float(np.std([r['macro_deg'] for r in rows])),per_fold={f:float(np.mean([r['per_fold'][f] for r in rows])) for f in FOLDS}))
summary=dict(status='complete',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),coverage=coverage,table=table,paired_angles=str(OUT/'paired_angles.jsonl'))
atomic(OUT/'summary.json',summary)
atomic(ROOT/'outputs/_reporting/gafa_current.json',dict(status='complete',summary_path=str(OUT/'summary.json'),protocol_path=str(OUT/'protocol.json')))
subprocess.run(['python3',str(ROOT/'outputs/_reporting/update_cvgte_results.py')],check=True)
print(json.dumps(summary,ensure_ascii=False,indent=2))
