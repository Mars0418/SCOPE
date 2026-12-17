"""Six-view GT / frozen-DINO baseline / prior result, kept on the server."""
import html
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .training import atomic_json

def render_results(records,baseline,predictions,output):
    output=Path(output);destination=output/'evaluation';(destination/'montages').mkdir(exist_ok=True)
    a={r['sample_id']:r for r in baseline};b={r['sample_id']:r for r in predictions};source={r['sample_id']:r for r in records}
    scored=sorted((float((a[s]['distance_3d']+b[s]['distance_3d'])/2),s) for s in a if a[s]['distance_3d'] is not None and b[s]['distance_3d'] is not None)
    selected={}
    for tag,index in [('best_joint_error',0),('median_joint_error',len(scored)//2),('worst_joint_error',len(scored)-1)]:
        if scored:selected.setdefault(scored[index][1],[]).append(tag)
    gallery=[]
    for sid,tags in selected.items():
        canvas=Image.new('RGB',(448*3,500*2+70),'#111827');draw=ImageDraw.Draw(canvas)
        draw.text((12,10),sid+' | '+','.join(tags),fill='white')
        draw.text((12,32),'Yellow: true GT2D | Cyan: direct XYZ baseline | Magenta: GazeLLE-prior XYZ',fill='white')
        for i,view in enumerate(source[sid]['views']):
            panel=Image.new('RGB',(448,500),'#374151');image=cv2.imread(view['image'])
            if image is not None:
                image=cv2.resize(image,(448,448));S=np.diag([448/view['width'],448/view['height'],1.]);K=S@np.asarray(view['K'],float)
                if view.get('distortion'):image=cv2.undistort(image,K,np.asarray(view['distortion'],float),None,K)
                panel.paste(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),(0,0))
            d=ImageDraw.Draw(panel);va,vb=a[sid]['views'][i],b[sid]['views'][i];notes=[]
            for label,xy,color,front in [('GT',va['gt_uv'],'#ffff00',True),('B',va['predicted_uv'],'#00ffff',va['predicted_in_front']),('P',vb['predicted_uv'],'#ff00ff',vb['predicted_in_front'])]:
                if not front:notes.append(label+':behind');continue
                if xy is None:notes.append(label+':invalid');continue
                x,y=np.asarray(xy)*448
                if 0<=x<448 and 0<=y<448:
                    d.ellipse((x-7,y-7,x+7,y+7),outline=color,width=3);d.text((x+9,y-5),label,fill=color)
                else:notes.append(label+':out')
            d.text((8,452),view['camera']+' | '+','.join(notes),fill='white')
            d.text((8,474),f"Inout B={va['inout_probability']:.2f} P={vb['inout_probability']:.2f}",fill='white')
            canvas.paste(panel,((i%3)*448,70+(i//3)*500))
        filename=sid.replace('/','_')+'.jpg';canvas.save(destination/'montages'/filename,quality=92)
        with Image.open(destination/'montages'/filename) as test:test.verify()
        gallery.append(dict(sample_id=sid,selection=tags,image='montages/'+filename,
            baseline_distance3d=a[sid]['distance_3d'],prior_distance3d=b[sid]['distance_3d']))
    atomic_json(destination/'gallery.json',dict(selection_criterion='Joint baseline/prior mean 3D error; examples are not cherry-picked by improvement',examples=gallery,
        qa_note='Images programmatically decoded; human visual review still required'))
    cards=''.join('<section><h2>'+html.escape(g['sample_id'])+'</h2><p>'+html.escape(','.join(g['selection']))+'</p><img src="'+g['image']+'"></section>' for g in gallery)
    page='<!doctype html><meta charset="utf-8"><title>GT-only XYZ prior comparison</title><style>body{background:#111827;color:white;font:16px sans-serif;margin:24px}img{max-width:100%}a{color:#67e8f9}</style><h1>GT-only: unchanged XYZ vs GazeLLE prior</h1><p>Yellow GT2D; cyan baseline; magenta prior. Behind-camera and out-of-frame predictions are marked, not drawn at fabricated pixels.</p><p><a href="metrics.json">metrics</a> | <a href="comparison.json">comparison</a> | <a href="gallery.json">selection</a></p>'+cards
    (destination/'index.html').write_text(page)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for axis,path,title in [(axes[0],Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/dino_xyz_v1/gt/history.json'),'Baseline'),(axes[1],output/'gt/history.json','GazeLLE prior')]:
        rows=json.loads(path.read_text())
        for split in ('train','val'):axis.plot([r['epoch'] for r in rows],[r[split]['loss'] for r in rows],label=split)
        axis.set_title(title);axis.set_xlabel('Epoch');axis.set_ylabel('Same loss');axis.legend()
    fig.tight_layout();fig.savefig(destination/'training_curves.png',dpi=150);plt.close(fig)
    rows=json.loads((destination/'comparison.json').read_text())['rows']
    lines=['# GT-only XYZ prior comparison','','| Model | N | 3D raw unit | 2D normalized | Angle deg | In/out AP |','|---|---:|---:|---:|---:|---:|']
    for row in rows:
        vals=[row['distance_3d']['mean'],row['distance_2d_normalized']['mean'],row['angle_degrees_using_evaluation_gt_eye']['mean'],row['inout_ap']]
        lines.append('| '+row['model']+' | '+str(row['predicted_samples'])+' | '+' | '.join('NA' if x is None else f'{x:.5f}' for x in vals)+' |')
    lines+=['','Only direct XYZ baseline vs prior isolates the prior addition. Ray comparisons change architecture and losses.','3D units remain raw_calibration_unit until independently verified. One Kitchen holdout; not four-fold average.']
    (destination/'comparison.md').write_text('\n'.join(lines)+'\n')
