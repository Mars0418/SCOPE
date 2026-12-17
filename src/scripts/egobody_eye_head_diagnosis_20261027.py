"""Audit eye provenance and prepare exact training crop overlays without changing inputs."""
from pathlib import Path
import sys,os,json,csv,io,datetime,collections
import numpy as np,cv2
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');sys.path.insert(0,str(R/'src'))
G=R/'outputs/egobody_gaze400_noh52_v1/curves/cases_20261026_232155_EDT';D=G/'diagnosis_20261027'
from experiments.egobody_gaze400_v1.prepare import gt_source
from experiments.egobody_gaze400_v1.base import raw_meta,raw_dir
reader=gt_source().ArchiveReader();sel=json.loads((G/'selection.json').read_text())['cases'];groups=collections.defaultdict(list)
for c in sel:groups[c['row']['recording']].append(c)
cams=json.loads((R/'outputs/egobody_gaze400_v1/cameras.json').read_text());params=json.loads((R/'outputs/egobody_full_gt_20261021/camera_parameters.json').read_text());reports=[]
for rec,cases in groups.items():
 idx=gt_source().load_index(rec);T=np.array(idx['calibration']['cal_trans/holo_to_kinect12.json']['trans'])
 rows=list(csv.reader(io.StringIO(reader.read('egocentric_gaze.zip',idx['gaze'][0]).decode('utf-8-sig'))))
 times=np.array([int(r[0]) for r in rows],np.int64)
 pvtext=reader.read('egocentric_color.zip',idx['pv'][0]).decode('utf-8-sig')
 pvs={r[0]:r for r in csv.reader(pvtext.splitlines()[1:]) if r}
 for c in cases:
  row=c['row'];fid=str(row['frame']);ts=int(Path(idx['ego'][fid][-1]).name.split('_')[0]);gi=int(np.argmin(np.abs(times-ts)));raw=np.array(rows[gi],float)
  eye_holo=raw[852:855];head_holo=raw[1:17].reshape(4,4)[:3,3];pv=np.array(pvs[str(ts)][3:19],float).reshape(4,4)
  eye=T[:3,:3]@eye_holo+T[:3,3];head=T[:3,:3]@head_holo+T[:3,3];pvpos=T[:3,:3]@pv[:3,3]+T[:3,3]
  cached=json.loads(raw_meta(row).read_text());dest=G/c['case_id']
  with np.load(raw_dir(row)/'geometry.npz') as z:a={k:z[k] for k in ['head_uv','head_valid','head_point_valid','K','RT','view_present']}
  views=[]
  for v in cached['views']:
   k=v['slot'];K=a['K'][k];rt=a['RT'][k];world=eye
   cm=rt[:,:3]@world+rt[:,3];uv=(K@cm)[:2]/cm[2]
   # Independently use OpenCV pinhole projection in the undistorted display frame.
   independent=cv2.projectPoints(cm[None],np.zeros(3),np.zeros(3),K,np.zeros(5))[0].reshape(2)
   box=None if v['head_bbox_undistorted'] is None else np.array(v['head_bbox_undistorted'])*np.array([448/v['width'],448/v['height']]*2)
   grid_err=None
   if box is not None:
    gx=box[0]+(np.arange(3)+.5)/3*(box[2]-box[0]);gy=box[1]+(np.arange(3)+.5)/3*(box[3]-box[1]);xx,yy=np.meshgrid(gx,gy)
    grid_err=float(np.max(np.abs(np.stack([xx.ravel(),yy.ravel()],-1)-a['head_uv'][k]*448)))
   points={}
   for name,p in [('eye',eye),('headset_head',head),('pv_camera',pvpos)]:
    cp=rt[:,:3]@p+rt[:,3];pr=K@cp;points[name]=dict(pixel=(pr[:2]/pr[2]).tolist(),z=float(cp[2]))
   cam=cams[rec][v['camera']];KK=np.array(cam['K']);rv,_=cv2.Rodrigues(rt[:,:3])
   rawuv=cv2.projectPoints(eye[None],rv,rt[:,3],KK,np.array(cam['distortion']))[0].reshape(2)
   # Difference in display coordinates if distortion had been ignored on raw RGB.
   undist_native=uv*np.array([v['width']/448,v['height']/448])
   distortion_shift=float(np.linalg.norm((rawuv-undist_native)*[448/v['width'],448/v['height']]))
   views.append(dict(camera=v['camera'],slot=k,training_head_box_448=None if box is None else box.tolist(),head_grid_max_error_px=grid_err,pinhole_projection_max_error_px=float(np.max(np.abs(uv-independent))),distortion_shift_448_px=distortion_shift,points=points))
  depth=[]
  if c['case_id']=='mixed_s42__worst':
   for cam,entry in idx['depth'][fid].items():
    im=cv2.imdecode(np.frombuffer(reader.read('kinect_depth.zip',entry),np.uint8),cv2.IMREAD_UNCHANGED).astype(float)*.000125
    valid=(im>=.1)&(im<=8)&np.isfinite(im)
    depth.append(dict(camera=cam,shape=list(im.shape),valid_pixels=int(valid.sum()),valid_fraction=float(valid.mean())))
  start=gi;end=gi
  while start>0 and np.linalg.norm(np.array(rows[start-1][852:855],float)-eye_holo)<1e-5:start-=1
  while end+1<len(rows) and np.linalg.norm(np.array(rows[end+1][852:855],float)-eye_holo)<1e-5:end+=1
  head_start=np.array(rows[start][1:17],float).reshape(4,4)[:3,3]
  stale=dict(gaze_valid_flag=int(raw[851]),identical_eye_origin_rows=end-start+1,since_origin_change_ms=float((times[gi]-times[start])/10000),origin_constant_span_ms=float((times[end]-times[start])/10000),head_motion_since_origin_change_cm=float(100*np.linalg.norm(head_holo-head_start)),record_is_not_independent_image_eye_annotation=True)
  report=dict(temporal_staleness=stale,case_id=c['case_id'],sample_id=c['sample_id'],eye_source='official HoloLens gaze origin columns 852:855 transformed by holo_to_kinect12; not independently annotated exocentric eye pixels',head_box_source='training-generated 30 cm camera-facing crop around projected eye, 40 percent vertical position; not official bbox annotations',frame_id=row['frame'],all_rgb_frame_ids_match=all(int(Path(e[-1]).stem.split('_')[-1])==row['frame'] for e in row['rgb_entries'].values()),gaze_rgb_dt_ms=float(abs(int(times[gi])-ts)/10000),source_eye_difference_m=float(np.linalg.norm(eye-np.array(row['eye_annotation_master_m']))),eye_headset_head_distance_cm=float(100*np.linalg.norm(eye-head)),eye_pv_camera_distance_cm=float(100*np.linalg.norm(eye-pvpos)),headset_head_master_m=head.tolist(),pv_camera_master_m=pvpos.tolist(),views=views,source_sensor_depth=depth,raw_valid_pi3x_points=cached['consistency']['raw_valid_points'],post_consistency_points=cached['consistency']['consistent_points'],cached_proposal_points=cached['proposal_points'],consistency_retention=cached['consistency']['consistency_retention'])
  (dest/'eye_head_diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');reports.append(report)
  print(c['case_id'],'eye-head cm',round(report['eye_headset_head_distance_cm'],2),'eye-pv cm',round(report['eye_pv_camera_distance_cm'],2),'dt',report['gaze_rgb_dt_ms'],flush=True)
reader.close()
(D/'eye_head_diagnosis.json').write_text(json.dumps(dict(status='complete',cases=reports,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),ensure_ascii=False,indent=2)+'\n')
