"""Read-only dense depth cache diagnostic; no new model inference."""
from pathlib import Path
import sys,json
import numpy as np
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');sys.path.insert(0,str(R/'src'));G=R/'outputs/egobody_gaze400_noh52_v1/curves/cases_20261026_232155_EDT'
from experiments.egobody_gaze400_v1.base import raw_meta,raw_dir
records=[]
for c in json.loads((G/'selection.json').read_text())['cases']:
 if c['case_id'] not in ['mixed_s42__worst','kitchen_gfloor_s42__worst']:continue
 row=c['row'];meta=json.loads(raw_meta(row).read_text());dest=G/c['case_id']
 with np.load(raw_dir(row)/'geometry.npz') as z:a={k:z[k] for k in z.files if k in ['depth_m','depth_valid','K','RT','view_present','proposal_cloud']}
 dense=[]
 for v in np.flatnonzero(a['view_present']):
  yy,xx=np.where(a['depth_valid'][v]);p=np.stack([xx,yy,np.ones(len(xx))],-1)@np.linalg.inv(a['K'][v]).T
  p*=a['depth_m'][v,yy,xx,None];p=(p-a['RT'][v,:,3])@a['RT'][v,:,:3]
  sel=np.linspace(0,len(p)-1,min(4000,len(p))).astype(int);dense.append(p[sel])
 dense=np.concatenate(dense).astype(np.float32)
 np.savez_compressed(dest/'dense_pi3x_depth_diagnostic.npz',points=dense)
 cloud=a['proposal_cloud'];gt=np.array(c['new_prediction']['target_xyz_master_m']);lo=cloud.min(0);hi=cloud.max(0);bound=np.maximum(np.maximum(lo-gt,gt-hi),0)
 report=dict(case_id=c['case_id'],sample_id=c['sample_id'],diagnostic_method='Read existing rasterized pre-correspondence Pi3X depth cache and unproject with cached official cameras. Diagnostic background only; not re-inferred raw Pi3X point map.',cache_sha256=meta['geometry_sha256'],alignment=meta['alignment'],consistency=meta['consistency'],proposal_points=len(cloud),proposal_bbox_min_m=lo.tolist(),proposal_bbox_max_m=hi.tolist(),proposal_bbox_extent_m=(hi-lo).tolist(),proposal_aabb_distance_to_gt_m=float(np.linalg.norm(bound)),depth_valid_pixels=a['depth_valid'].sum((1,2)).tolist(),display_backprojected_depth_points=len(dense),training_inputs_unchanged=True)
 (dest/'geometry_diagnosis.json').write_text(json.dumps(report,indent=2)+'\n');records.append(report)
 print(json.dumps(report),flush=True)
(G/'diagnosis_20261027/geometry_diagnosis.json').write_text(json.dumps(dict(status='complete',results=records),indent=2)+'\n')
