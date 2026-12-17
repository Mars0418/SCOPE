import json,numpy as np,datetime
from pathlib import Path
r=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');o=r/'outputs/gazed_gfie_rebuild_v1'
rows=[json.loads(l) for l in (o/'per_sample_metrics.jsonl').read_text().splitlines()]
prep={x['sample_id']:x for x in map(json.loads,(o/'prepare_audit.jsonl').read_text().splitlines())}
d=np.array([x['predicted_direction'] for x in rows]);t=np.array([x['reference_direction'] for x in rows])
xycorr=[];predhead=[];inputhead=[];length=[];clip=[];noclip=[]
for row in rows:
 sid=row['sample_id'];fn=sid.replace('/','__');z=np.load(o/'inputs'/(fn+'.npz'));p=np.load(o/'predictions'/(fn+'.npy')).mean(0)
 ip=z['pose_pixels'];head=(p[15]+p[17])/2;ih=(ip[15]+ip[17])/2
 predhead.append(float(head[1]-p[2,1]));inputhead.append(float(ih[1]-ip[2,1]))
 length.append(float(np.linalg.norm(p[19]-head)))
 xycorr.append([float(np.corrcoef(p[:19,j],ip[:19,j])[0,1]) for j in [0,1]])
 (clip if prep[sid]['crop_clipped'] else noclip).append(row['angular_error_deg'])
s=dict(scope='Posthoc diagnostics on frozen v1 outputs; no altered predictions or test-based parameter selection',
 n=len(rows),predicted_gaze_y_negative_count=int((d[:,1]<0).sum()),reference_gaze_y_positive_count=int((t[:,1]>0).sum()),
 predicted_eye_above_pelvis_count=int((np.array(predhead)<0).sum()),input_eye_above_pelvis_count=int((np.array(inputhead)<0).sum()),
 median_input_vs_predicted_body_xy_correlation=np.median(xycorr,axis=0).tolist(),
 direction_same_axis_correlation=[float(np.corrcoef(d[:,j],t[:,j])[0,1]) for j in range(3)],
 predicted_gaze_joint_distance_m=dict(median=float(np.median(length)),p05=float(np.percentile(length,5)),p95=float(np.percentile(length,95))),
 clipped_crops=dict(n=len(clip),mae_deg=float(np.mean(clip))),unclipped_crops=dict(n=len(noclip),mae_deg=float(np.mean(noclip))),
 interpretation='Body output vertical coordinate agrees with image coordinate direction; gaze output is often upward while reference is downward. Both clipped and unclipped subsets are poor. These observations do not identify a correction or prove a label sign error.',
 completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(o/'failure_localization.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
