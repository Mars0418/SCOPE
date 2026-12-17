
"""Six-view GT-only prediction comparisons and candidate/GT geometry diagnostics."""
import json,html
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def render(rows,predictions,directory):
    from .surface_experiment import arrays
    byid={s:{r['sample_id']:r for r in values} for s,values in predictions.items()}
    scored=sorted([(r['distance_3d'],r['sample_id']) for r in predictions['uniform'] if r['distance_3d'] is not None])
    if not scored:return
    selected=[('uniform_best',scored[0][1]),('uniform_median',scored[len(scored)//2][1]),('uniform_worst',scored[-1][1])]
    delta=sorted([(byid['surface_mixed'][sid]['distance_3d']-d,sid) for d,sid in scored])
    selected += [('largest_improvement',delta[0][1]),('largest_regression',delta[-1][1])]
    source={r['sample_id']:r for r in rows};cards=[]
    colors={'GT':(255,220,30),'uniform':(0,220,255),'surface_mixed':(255,70,215)}
    for rank,sid in selected:
        row=source[sid];a=arrays(row['cache_path']);canvas=Image.new('RGB',(3*448,2*478),(17,25,36))
        draw=ImageDraw.Draw(canvas)
        for i,v in enumerate(row['views']):
            image=cv2.cvtColor(cv2.imread(v['image']),cv2.COLOR_BGR2RGB)
            image=cv2.resize(image,(448,448),interpolation=cv2.INTER_AREA)
            im=Image.fromarray(cv2.undistort(image,a['K'][i],np.array(v['distortion'],float),None,a['K'][i]))
            ink=ImageDraw.Draw(im)
            gt=byid['uniform'][sid]['views'][i]['gt_uv']
            entries=[('GT',gt)]+[(s,byid[s][sid]['views'][i]['predicted_uv']) for s in ['uniform','surface_mixed']]
            for name,uv in entries:
                if uv is None:continue
                x,y=np.array(uv)*448
                if not np.isfinite([x,y]).all():continue
                if 0<=x<448 and 0<=y<448:
                    ink.ellipse((x-6,y-6,x+6,y+6),outline=colors[name],width=3)
                    ink.text((x+8,y),name,fill=colors[name])
                else:ink.text((6,6+list(colors).index(name)*16),name+' out-of-frame',fill=colors[name])
            x,y=i%3*448,i//3*478
            canvas.paste(im,(x,y+30));draw.text((x+10,y+9),v['camera'],fill='white')
        stem=rank+'_'+sid.replace('/','__');canvas.save(directory/(stem+'.jpg'),quality=90)
        values={s:byid[s][sid]['distance_3d'] for s in byid}
        cards.append('<section><h2>'+rank+' — '+html.escape(sid)+'</h2><p>3D raw distance: '+
            html.escape(json.dumps(values))+'</p><img src="'+stem+'.jpg"></section>')
    page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GT-only surface sampling</title><style>body{background:#111924;color:white;font:16px/1.7 system-ui;margin:24px}img{max-width:100%}a{color:#7cc8ff}section{margin:30px 0}</style><h1>Pi3X: GT-only uniform vs surface-mixed</h1><p>Yellow: GT; cyan: uniform; magenta: mixed. Includes improvement and regression cases, not only successes.</p><p><a href="metrics.json">metrics</a> · <a href="../coverage.json">candidate coverage</a></p>'+''.join(cards)
    (directory/'index.html').write_text(page)
    (directory/'gallery.json').write_text(json.dumps(dict(selection=selected,criterion='uniform error best/median/worst plus paired best/worst difference',colors=colors),indent=2))
def candidate_gallery(smoke=False):
    from .surface_experiment import path,allrows,arrays,OLD
    from .surface_sampling import queries
    from .training import read_jsonl
    from .evaluation import valid_point
    directory=path(smoke)/'coverage_gallery';directory.mkdir(parents=True,exist_ok=True)
    rows=allrows(smoke);labels={r['sample_id']:r for r in read_jsonl(OLD/'evaluation_only.jsonl')}
    cards=[]
    for scene in ['Commons','Kitchen','Lab','Shop']:
        choices=[r for r in rows if r['scene']==scene]
        if not choices:continue
        # Predetermined first input ID, never selected by error.
        r=sorted(choices,key=lambda x:x['sample_id'])[0];a=arrays(r['cache_path'])
        eye=a['eye_xyz_m'];gt=valid_point(labels.get(r['sample_id'],{}).get('target_3d',{}))
        fig=plt.figure(figsize=(9,7));ax=fig.add_subplot(111,projection='3d')
        cloud=a['proposal_cloud']
        if len(cloud)>5000:cloud=cloud[np.linspace(0,len(cloud)-1,5000,dtype=int)]
        ax.scatter(*cloud.T,c='gray',alpha=.15,s=.5,label='Pi3X supported surface')
        for s,c in [('uniform','#02acc9'),('surface_mixed','#c52b9f')]:
            q,_=queries(a,r['sample_id'],s)
            ax.scatter(*q.T,c=c,s=1.8,alpha=.6,label=s)
        ax.scatter(*eye,c='red',s=50,label='estimated eye')
        if gt is not None:ax.scatter(*gt,c='#f5b000',marker='*',s=110,label='evaluation-only GT')
        ax.set_title(r['sample_id']+' / '+r['split']);ax.legend(fontsize=8)
        ax.set_xlabel('X raw');ax.set_ylabel('Y raw');ax.set_zlabel('Z raw');ax.view_init(25,-60)
        fig.tight_layout();fig.savefig(directory/(scene+'.png'),dpi=140);plt.close(fig)
        cards.append('<h2>'+scene+' '+r['split']+'</h2><img src="'+scene+'.png">')
    (directory/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui}img{max-width:100%}</style><h1>Candidate coverage diagnostic; GT evaluation only</h1>'+''.join(cards))
