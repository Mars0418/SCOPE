from pathlib import Path
import json,numpy as np,datetime,hashlib
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');O=ROOT/'outputs/gazed_gfie_rebuild_v1'
P=O/'per_sample_metrics.jsonl'
rows=[json.loads(x) for x in P.read_text().splitlines()]
assert len(rows)==6281 and all(x['status']=='ok' for x in rows)
pred=np.array([x['predicted_direction'] for x in rows],np.float64)
ref=np.array([x['reference_direction'] for x in rows],np.float64)
pred/=np.linalg.norm(pred,axis=1,keepdims=True);ref/=np.linalg.norm(ref,axis=1,keepdims=True)
def errors(sign):return np.degrees(np.arccos(np.clip((pred*np.array(sign)*ref).sum(1),-1,1)))
base=errors([1,1,1]);yb=errors([1,-1,1])
cases=[]
for key,sign in [('original',[1,1,1]),('Y',[1,-1,1]),('XY',[-1,-1,1]),('YZ',[1,-1,-1]),('XYZ',[-1,-1,-1])]:
 e=errors(sign)
 cases.append(dict(name=key,sign=sign,n=len(e),mean_deg=float(e.mean()),median_deg=float(np.median(e)),p90_deg=float(np.percentile(e,90)),
  delta_mean_vs_y=float(e.mean()-yb.mean()),better_than_y=int((e<yb-1e-9).sum()),worse_than_y=int((e>yb+1e-9).sum()),
  per_recording=[dict(scene=s,n=sum(x['scene']==s for x in rows),mean_deg=float(e[np.array([x['scene']==s for x in rows])].mean())) for s in sorted(set(x['scene'] for x in rows))]))
assert abs(next(x for x in cases if x['name']=='XYZ')['mean_deg']-(180-base.mean()))<1e-8
result=dict(scope='User-requested posthoc axis-sign diagnosis on all frozen predictions. Fixed Y flip, compare optional X/Z flips. Not a corrected official benchmark or training/validation selection.',
 n_expected=6281,n_evaluated=len(rows),n_failed=0,input_file=str(P),input_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),
 formula='degrees(acos(clip(dot(normalize(sign*prediction),normalize(reference)),-1,1)))',
 cases=cases,check_xyz_equals_180_minus_original=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
dest=O/'yflip_examples_v1/axis_sign_comparison.json'
assert not dest.exists(),dest
dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
