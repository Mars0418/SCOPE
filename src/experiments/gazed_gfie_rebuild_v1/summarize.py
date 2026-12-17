"""Independent float64 angle calculation: only this stage reads reference labels."""
from support import *
from collections import Counter,defaultdict
import torch
from common.loss import mean_angular_error
rows=readl(OUT/'manifest.jsonl');prep=readl(OUT/'prepare_audit.jsonl');inf=readl(OUT/'infer_audit.jsonl')
assert len(rows)==6281 and len({r['sample_id'] for r in rows})==6281
prep={r['sample_id']:r for r in prep};inf={r['sample_id']:r for r in inf}
assert set(prep)=={r['sample_id'] for r in rows}
assert set(inf)=={k for k,v in prep.items() if v['status']=='ok'}
ledger=[];diffs=[];angles=[];per=defaultdict(list)
for r in rows:
    sid=r['sample_id'];p=prep[sid];z=dict(sample_id=sid,scene=r['scene'])
    if p['status']!='ok':z.update(status='input_failed',reason=p['reason'])
    elif inf[sid]['status']!='ok':z.update(status='prediction_failed',reason=inf[sid]['reason'])
    else:
        pred=inf[sid];reference=unit(np.array(r['target'])-r['eye']);a=float(angle(pred['direction'],reference))
        joints=np.load(pred['predicted_joints_file']);assert sha(pred['predicted_joints_file'])==pred['sha256']
        mean=joints.astype(np.float64).mean(0);recomputed=unit(mean[-1]-(mean[15]+mean[17])/2)
        a64=float(angle(recomputed,reference));assert abs(a-a64)<.01
        # Reference eyes at zero and gaze at 0.3*d preserve the loader's metric.
        t=torch.zeros(1,1,20,3);t[0,0,-1]=torch.from_numpy((.3*reference).astype(np.float32))
        off=float(mean_angular_error(torch.from_numpy(joints[None,None,:,None]),t,17,15)[0])
        if not np.isfinite(off) or abs(off-a64)>.02:raise ValueError((sid,off,a64))
        diffs.append(abs(off-a64));angles.append(a64);per[r['scene']].append(a64)
        z.update(status='ok',angular_error_deg=a64,official_metric_deg=off,predicted_direction=recomputed.tolist(),reference_direction=reference.tolist())
    ledger.append(z)
writel(OUT/'per_sample_metrics.jsonl',ledger)
counts=Counter(r['status'] for r in ledger)
summary=dict(status='completed',scope='GFIE full-test evaluation with reconstructed preprocessing; NOT exact author reproduction',
    n_expected=6281,n_evaluated=len(angles),n_input_failed=counts['input_failed'],n_prediction_failed=counts['prediction_failed'],
    coverage=len(angles)/6281,mean_angular_error_deg=float(np.mean(angles)),median_angular_error_deg=float(np.median(angles)),
    per_recording=[dict(scene=s,n_expected=sum(r['scene']==s for r in rows),n_evaluated=len(per[s]),
        mean_deg=float(np.mean(per[s])) if per[s] else None,median_deg=float(np.median(per[s])) if per[s] else None) for s in sorted({r['scene'] for r in rows})],
    official_metric_max_abs_difference_deg=max(diffs),protocol_sha256=sha(OUT/'protocol.json'),
    manifest_sha256=sha(OUT/'manifest.jsonl'),prepare_summary=json.loads((OUT/'prepare_summary.json').read_text()),infer_summary=json.loads((OUT/'infer_summary.json').read_text()),
    preprocessing_diagnostics=dict(low_person_score=sum(r.get('low_confidence',False) for r in prep.values()),clipped_crops=sum(r.get('crop_clipped',False) for r in prep.values()),
        failures=Counter(r.get('reason') for r in prep.values() if r['status']!='ok')),
    completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
atomic(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
