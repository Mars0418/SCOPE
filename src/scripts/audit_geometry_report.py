
"""Read-only audit of saved geometry; report figures remain on the server."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/geometry_compare_4scenes'
REPORT=OUT/'analysis';REPORT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
models=['mapanything','da3','pi3x'];scenes=['Commons','Kitchen','Lab','Shop']
summary=json.loads((OUT/'summary.json').read_text());metrics=summary['records']
def projection_error(points,poses,K,mask):
    errors=[]
    for i in range(6):
        rt=np.linalg.inv(poses[i]);p=points[i]@rt[:3,:3].T+rt[:3,3]
        q=p@K[i].T
        yy,xx=np.mgrid[:p.shape[0],:p.shape[1]]
        with np.errstate(divide='ignore',invalid='ignore'):
            pixel=q[...,:2]/q[...,2:]
        error=np.linalg.norm(pixel-np.stack([xx,yy],-1),axis=-1)
        valid=mask[i]&np.isfinite(error)&(p[...,2]>0)
        errors.extend(error[valid][::20].tolist())
    return {'median_px':float(np.median(errors)),'p95_px':float(np.percentile(errors,95))}
audit=[]
for scene in scenes:
    for model in models:
        d=OUT/'results'/scene/model/'original'
        with np.load(d/'geometry.npz') as a:
            own=projection_error(a['native_points'],a['predicted_poses'],a['predicted_K'],a['valid'])
            calibrated=projection_error(a['points'],a['poses'],a['K'],a['valid'])
            focal=(a['predicted_K'][:,[0,1],[0,1]]/a['K'][:,[0,1],[0,1]]-1)*100
            principal=(a['predicted_K'][:,:2,2]-a['K'][:,:2,2])
            row=dict(scene=scene,model=model,native_self_projection=own,
                official_calibration_projection=calibrated,
                focal_relative_difference_percent_median=float(np.median(np.abs(focal))),
                principal_point_difference_px_median=float(np.median(np.linalg.norm(principal,axis=-1))))
            audit.append(row)
(REPORT/'calibration_audit.json').write_text(json.dumps(audit,indent=2))
for suffix in ['native','consistent']:
    thumbw,thumbh=600,455
    canvas=Image.new('RGB',(3*thumbw,4*(thumbh+35)+45),'#111924');draw=ImageDraw.Draw(canvas)
    for j,model in enumerate(models):draw.text((j*thumbw+15,15),model,fill='white')
    for i,scene in enumerate(scenes):
        for j,model in enumerate(models):
            im=Image.open(OUT/'review'/f'{scene}_{model}_original_{suffix}.png').convert('RGB')
            im=im.resize((thumbw,thumbh))
            x,y=j*thumbw,45+i*(thumbh+35)
            draw.text((x+15,y+8),scene+' / '+suffix,fill='white');canvas.paste(im,(x,y+35))
    canvas.save(REPORT/f'comparison_{suffix}.jpg',quality=88)
colors=['#fc9d67','#79bcff','#82d8ad']
fig,axes=plt.subplots(1,3,figsize=(15,4.5))
for j,(field,label) in enumerate([
    ('median','Cross-view relative depth difference: median (%)'),
    ('p95','Cross-view relative depth difference: P95 (%)'),
    ('retention','Consistent / native valid points (%)')]):
    for k,model in enumerate(models):
        rows=[next(m for m in metrics if m['scene']==scene and m['model']==model) for scene in scenes]
        values=[m['consistency']['consistency_retention']*100 if field=='retention' else
            m['consistency']['crossview_relative_depth_error'][field]*100 for m in rows]
        axes[j].bar(np.arange(4)+(k-1)*.25,values,width=.23,label=model,color=colors[k])
    axes[j].set_xticks(np.arange(4),scenes);axes[j].set_title(label,fontsize=10)
    axes[j].grid(axis='y',alpha=.25);axes[j].set_axisbelow(True)
axes[0].legend(fontsize=9);fig.suptitle('Four snapshots only — diagnostics, NOT ground-truth reconstruction accuracy',fontsize=12)
fig.tight_layout();fig.savefig(REPORT/'diagnostics.png',dpi=160);plt.close(fig)
print(json.dumps(audit,indent=2))
print('ANALYSIS_FIGURES_READY',REPORT)
