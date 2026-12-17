"""Official public teacher datasets and input-only camera audit."""
import argparse
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from .common import ROOT,OUT,rows,atomic,digest

DATASETS={
 'gf':('https://www.dropbox.com/s/3ejt9pm57ht2ed4/gazefollow_extended.zip?dl=1',6724388770),
 'vat':('https://www.dropbox.com/s/8ep3y1hd74wdjy5/videoattentiontarget.zip?dl=1',16290101337),
}

def download(which):
    dest=ROOT/'data/selfmvgte_teacher'/which;dest.mkdir(parents=True,exist_ok=True)
    ready=dest/'ready.json'
    if ready.exists():print(ready.read_text());return
    url,size=DATASETS[which];archive=dest/'source.zip'
    if not archive.exists() or archive.stat().st_size!=size:
        free=shutil.disk_usage(dest).free
        assert free>size+15*1024**3,('insufficient_disk',free,size)
        partial=dest/'source.zip.part'
        subprocess.run(['curl','--fail','--location','--retry','8','--retry-delay','15',
                        '--connect-timeout','30','--speed-time','120','--speed-limit','1024',
                        '--continue-at','-','--output',str(partial),url],check=True)
        assert partial.stat().st_size==size,(partial.stat().st_size,size)
        partial.replace(archive)
    sha=digest(archive)
    with zipfile.ZipFile(archive) as z:
        required=sum(i.file_size for i in z.infolist())
        assert shutil.disk_usage(dest).free>required+12*1024**3,('insufficient_extract_space',required)
        for i in z.infolist():
            p=(dest/i.filename).resolve()
            assert p.is_relative_to(dest.resolve()),i.filename
            z.extract(i,dest)
    if which=='gf':
        roots=list(dest.rglob('train_annotations_release.txt'));assert len(roots)==1,roots
        root=roots[0].parent
    else:
        roots=[p.parent for p in dest.rglob('annotations') if p.is_dir()];assert len(roots)==1,roots
        root=roots[0]
    script=ROOT/'src/vendor/gazelle/data_prep'/('preprocess_gazefollow.py' if which=='gf' else 'preprocess_vat.py')
    subprocess.run([str(ROOT/'envs/selfmvgte/bin/python'),str(script),'--data_path',str(root)],check=True)
    atomic(ready,dict(status='ready',data_root=str(root),url=url,archive_bytes=size,sha256=sha,
                      uncompressed_bytes=required,preprocess_sha256=digest(script)))
    print('DATASET_READY',which,ready.read_text(),flush=True)

def geometry(row):
    import numpy as np
    from cvgte.geometry import triangulate,directions_to_world,ray_frustum_interval,cone_rays,scene_scale
    from cvgte.preprocess import canonical_camera,undistort_pixel
    # Reuse original DINO/GaT/detector outputs only, never MapAnything geometry.
    with np.load(row['feature_cache_path'],allow_pickle=False) as a:
        directions=a['camera_directions_gat'];info=json.loads(str(a['eye_details_json']))
    ids=[];pixels=[];methods=[];K=[];RT=[]
    for i,v in enumerate(row['views']):
        k=canonical_camera(v,448);K.append(k)
        rt=np.asarray(v['RT']).copy();rt[:,3]*=.01;RT.append(rt) # verified MVGT centimetres -> metres
        box=v['head_bbox_xyxy']
        if box is None:methods.append('no_head');continue
        ids.append(i);det=info['detections'][i]
        if det.get('accepted') and 'eyes' in det:
            pixels.append(np.asarray(det['eyes']).mean(0));methods.append('detected_mid_eye')
        else:
            x1,y1,x2,y2=box
            pixels.append(undistort_pixel([[x1+.5*(x2-x1),y1+.4*(y2-y1)]],v,k)[0])
            methods.append('head_box_fallback')
    K=np.asarray(K);RT=np.asarray(RT)
    try:
        eye,err=triangulate(pixels,K[ids],RT[ids])
    except ValueError:
        pixels=[]
        for i in ids:
            v=row['views'][i];x1,y1,x2,y2=v['head_bbox_xyxy']
            pixels.append(undistort_pixel([[x1+.5*(x2-x1),y1+.4*(y2-y1)]],v,K[i])[0])
            methods[i]='head_box_fallback_invalid_triangulation'
        eye,err=triangulate(pixels,K[ids],RT[ids])
    # Paper baseline: equal average after basis and extrinsic rotation; no W1/look-at weighting.
    direction=directions_to_world(directions,RT[ids],np.diag([-1.,-1.,1.]))
    intervals=[ray_frustum_interval(eye,direction,k,rt,448,448) for k,rt in zip(K,RT)]
    intervals=[x for x in intervals if x is not None]
    assert intervals
    lo=max(.15,min(x[0] for x in intervals));hi=max(x[1] for x in intervals)
    return dict(K=K.astype('float32'),RT=RT.astype('float32'),eye_xyz_m=eye.astype('float32'),
                direction_world=direction.astype('float32'),rays_world=cone_rays(direction).astype('float32'),
                scene_scale_m=np.float32(scene_scale(eye,RT)),distance_interval_m=np.array([lo,hi],np.float32),
                image_hw=np.full((6,2),448,np.float32),head_available=np.array([v['head_bbox_xyxy'] is not None for v in row['views']]),
                camera_directions_gat=directions,eye_methods=np.array(methods),eye_reprojection_error_px=err)

def audit():
    import numpy as np
    results=[]
    for row in rows():
        try:
            a=geometry(row);lo,hi=a['distance_interval_m']
            results.append(dict(sample_id=row['sample_id'],split=row['split'],finite=bool(np.isfinite(hi)),
                                lo=float(lo),hi=float(hi) if np.isfinite(hi) else None,
                                eye_methods=a['eye_methods'].tolist()))
        except Exception as e:results.append(dict(sample_id=row['sample_id'],error=str(e)))
    atomic(OUT/'geometry_audit.json',dict(samples=len(results),unbounded=sum(r.get('finite') is False for r in results),
          failures=sum('error' in r for r in results),records=results))
    print('GEOMETRY_AUDIT',len(results),'UNBOUNDED',sum(r.get('finite') is False for r in results),'FAILED',sum('error' in r for r in results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['gf','vat','audit']);a=p.parse_args()
    audit() if a.stage=='audit' else download(a.stage)
