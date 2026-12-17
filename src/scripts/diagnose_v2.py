"""Server-only eye/geometry diagnostics and six-view eye audit gallery."""
import argparse
import collections
import html
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
from cvgte.preprocess import canonical_camera
from cvgte.geometry import project
from cvgte.training import atomic_json,read_jsonl
p=argparse.ArgumentParser()
p.add_argument('--data',required=True);p.add_argument('--output',required=True)
a=p.parse_args();data=Path(a.data);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
records=read_jsonl(data/'manifest.jsonl')
def stats(values):
    return {'n':len(values),'mean':float(np.mean(values)) if values else None,
        'median':float(np.median(values)) if values else None,
        'p95':float(np.percentile(values,95)) if values else None}
methods=collections.Counter();reasons=collections.Counter();by_scene={}
eye_errors=[];pose_errors=[];maximums=[];selected={}
for r in records:
    method=r['eye_method'];methods[method]+=1
    if r.get('eye_fallback_reason'): reasons[r['eye_fallback_reason']]+=1
    counts=by_scene.setdefault(r['scene'],collections.Counter());counts[method]+=1
    eye_errors.append(r['eye_reprojection_mean_px'])
    pose_errors.append(r['geometry_pose_relative_rms'])
    maximums.append(r['radial_distance_interval'][1])
    selected.setdefault((r['scene'],method),r)
result={'samples':len(records),'eye_methods':dict(methods),'fallback_reasons':dict(reasons),
    'by_scene':{s:dict(v) for s,v in by_scene.items()},'eye_mean_reprojection_px':stats(eye_errors),
    'geometry_camera_center_relative_rms':stats(pose_errors),'radial_p95_maximum_raw_units':stats(maximums),
    'gt_used_for_input_or_selection':False,
    'note':'First available timestamp per scene+eye method; no gaze GT consulted; server images only.'}
atomic_json(out/'diagnostics.json',result)
gallery=[]
for (scene,method),r in selected.items():
    with np.load(r['cache_path'],allow_pickle=False) as cache:
        eye=cache['eye_xyz_m'];eye_info=json.loads(str(cache['eye_details_json']))
    canvas=Image.new('RGB',(1344,1070),'#111827');draw=ImageDraw.Draw(canvas)
    title=r['sample_id']+' | '+method
    draw.text((12,10),title,fill='white')
    draw.text((12,32),'RED: projected estimated eye | GREEN: accepted 2D eyes | ORANGE: rejected face landmarks',fill='white')
    for i,view in enumerate(r['views']):
        raw=cv2.imread(view['image']);raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        K=canonical_camera(view,448);dist=np.asarray(view['distortion'],float)
        image=cv2.undistort(cv2.resize(raw,(448,448),interpolation=cv2.INTER_AREA),K,dist,None,K)
        tile=Image.fromarray(image);td=ImageDraw.Draw(tile)
        box=view['head_bbox_xyxy']
        if box is not None:
            points=np.asarray([[box[0],box[1]],[box[2],box[3]]],float)
            mapped=cv2.undistortPoints(points[:,None],np.asarray(view['K'],float),dist,P=K).reshape(-1,2)
            td.rectangle([*mapped[0],*mapped[1]],outline='white',width=2)
        detection=eye_info['detections'][i]
        for point in detection.get('landmarks_full_undistorted',[])[:2]:
            xy=np.asarray(point)*[448/view['width'],448/view['height']]
            color='#22c55e' if detection['accepted'] else '#f59e0b'
            td.ellipse([xy[0]-4,xy[1]-4,xy[0]+4,xy[1]+4],outline=color,width=2)
        pixel,z=project(eye,np.asarray(view['K'])*np.array([[448/view['width']]*3,[448/view['height']]*3,[1]*3]),np.asarray(view['RT']))
        if z>0 and np.isfinite(pixel).all() and (pixel>=0).all() and (pixel<448).all():
            x,y=pixel;td.line([x-7,y,x+7,y],fill='#ef4444',width=2);td.line([x,y-7,x,y+7],fill='#ef4444',width=2)
        cx,cy=(i%3)*448,(i//3)*500+70
        canvas.paste(tile,(cx,cy))
        draw.text((cx+8,cy+452),view['camera']+' | '+detection.get('reason',''),fill='white')
    name=r['sample_id'].replace('/','_')+'.jpg'
    canvas.save(out/name,quality=92)
    with Image.open(out/name) as im: im.load();assert im.size==(1344,1070)
    gallery.append({'sample_id':r['sample_id'],'scene':scene,'eye_method':method,'image':name,'decode_verified':True})
atomic_json(out/'gallery.json',gallery)
content='<html><meta charset="utf-8"><title>V2 Eye Geometry Audit</title><body style="background:#111827;color:white">'
content+='<h1>V2 Eye/Geometry Audit</h1><p>Red: projected estimated eye. Green: accepted detection. Orange: rejected face landmarks. This is not gaze-target accuracy evaluation.</p>'
content+='<pre>'+html.escape(json.dumps(result,indent=2))+'</pre>'
for item in gallery: content+='<h2>'+html.escape(item['sample_id'])+'</h2><img width="100%" src="'+item['image']+'">'
content+='</body></html>'
(out/'index.html').write_text(content)
print(json.dumps(result,indent=2))
