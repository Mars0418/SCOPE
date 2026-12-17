"""Read-only GaT audit of one frozen test case. Does not train or change fusion."""
import sys,json,html,math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.optimize import minimize
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(R/'src'))
from cvgte import direction_swap_experiment as ds, w_series as w1, w2_adaptive_cone as w2
from cvgte.geometry import unit
from cvgte.direction_lookat import angle_deg
from cvgte.training import read_jsonl,atomic_json,file_hash
SID='Kitchen/07_14_01/0058'
OUT=R/'outputs/candidate_coverage_review_v1/direction_diagnostic'/SID.replace('/','__')
COL={'Cam1':'#00bfd8','Cam2':'#ff9c18','Cam3':'#b968f5','Cam5':'#286bff','W1/W2':'#f2384e','S2':'#999999','GT direction':'#30db71'}
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
def basis(g):
    ref=np.array([0.,1.,0.]) if abs(g[1])<.99 else np.array([1.,0.,0.])
    right=unit(np.cross(g,ref));up=unit(np.cross(right,g))
    return right,up
def angular(g,axis):
    right,up=basis(axis);f=np.asarray(g)@axis
    return np.degrees(np.arctan2([np.asarray(g)@right,np.asarray(g)@up],f))
def project(points,K,RT):
    camera=np.atleast_2d(points)@RT[:,:3].T+RT[:,3]
    h=camera@K.T
    with np.errstate(divide='ignore',invalid='ignore'):uv=h[:,:2]/h[:,2:]
    return uv,camera[:,2]
def ray(im,eye,direction,length,K,RT,color,width,dashed=False):
    uv,z=project(eye+np.linspace(0,length,350)[:,None]*direction,K,RT)
    rgb=tuple(bytes.fromhex(color[1:]));height,wide=im.shape[:2]
    visible=[]
    for j in range(1,len(uv)):
        if min(z[j-1:j+1])<=1e-5 or not np.isfinite(uv[j-1:j+1]).all():continue
        if np.abs(uv[j-1:j+1]).max()>1e7:continue
        p,q=np.rint(uv[j-1]).astype(int),np.rint(uv[j]).astype(int)
        ok,p,q=cv2.clipLine((0,0,wide,height),tuple(p),tuple(q))
        if ok:
            visible.append((p,q))
            if not dashed or (j//8)%2==0:cv2.line(im,p,q,rgb,width,cv2.LINE_AA)
    if len(visible)>8:
        p=visible[max(0,len(visible)-12)][0];q=visible[-1][1]
        if np.linalg.norm(np.array(p)-q)>4:cv2.arrowedLine(im,p,q,rgb,width,cv2.LINE_AA,tipLength=.5)
def marker(im,point,K,RT,color,style):
    uv,z=project(point,K,RT);q=uv[0]
    if z[0]>0 and np.isfinite(q).all() and (q>=0).all() and (q<[im.shape[1],im.shape[0]]).all():
        q=tuple(np.rint(q).astype(int));rgb=tuple(bytes.fromhex(color[1:]))
        cv2.drawMarker(im,q,rgb,style,20,3,cv2.LINE_AA)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    row=next(r for r in ds.rows_for('Kitchen') if r['sample_id']==SID)
    audit=next(r for r in read_jsonl(w1.OUT/'Kitchen/directions.jsonl') if r['sample_id']==SID)
    raw=next(r for r in read_jsonl(R/'outputs/direction_weight_grid_v1/gat_raw/Kitchen.jsonl') if r['sample_id']==SID)
    gt=next(r for r in read_jsonl(ds.V2/'evaluation_only.jsonl') if r['sample_id']==SID)
    lab=next(r for r in read_jsonl(ds.V2/'labels2d.jsonl') if r['sample_id']==SID)
    with np.load(row['cache_path']) as f:
        eye=f['eye_xyz_m'].astype(float);scale=float(f['scene_scale_m']);interval=f['distance_interval_m'].copy()
    target=ds.valid_point(gt['target_3d']);gt_eye=ds.valid_point(gt['eye_3d'])
    truth=unit(target-eye);g=unit(audit['direction_world']);s2=unit(ds.direction_table()[SID])
    theta=float(w2.table('Kitchen')[SID][1]);details=audit['views'];dirs=np.array([v['direction_world'] for v in details])
    alpha=np.array([v['alpha'] for v in details]);ids=[v['camera_index'] for v in details]
    old=np.maximum(np.cos(np.deg2rad([v['psi_deg'] for v in details])),0)+.15;old/=old.sum()
    assert np.allclose(unit((alpha[:,None]*dirs).sum(0)),g)
    assert angle_deg(unit((old[:,None]*dirs).sum(0)),s2)<.01
    by_camera={}
    for j,v in enumerate(details):
        d=dict(v,camera='Cam'+str(v['camera_index']+1),s2_alpha=float(old[j]),raw_vector=raw['raw'][j],
            error_deg=float(angle_deg(dirs[j],truth)),
            leave_out_error_deg=float(angle_deg(unit((np.delete(alpha,j)[:,None]*np.delete(dirs,j,axis=0)).sum(0)),truth)))
        by_camera[d['camera']]=d
    objective=lambda a:1-float(unit(a@dirs)@truth)
    opts=[minimize(objective,a,method='SLSQP',bounds=[(0,1)]*len(dirs),
          constraints=[{'type':'eq','fun':lambda a:a.sum()-1}],options={'ftol':1e-13,'maxiter':1000})
          for a in [np.ones(len(dirs))/len(dirs),*np.eye(len(dirs))]]
    best=min((o for o in opts if o.success),key=lambda o:o.fun)
    result=dict(sample_id=SID,mode='read-only diagnostic, no inference changes, no training',
        reference='Original review is S2; smooth weights are W1 and W2; W2 only changes cone.',
        eye=eye,gt_eye=gt_eye,target=target,eye_method=row['eye_method'],scene_scale=scale,distance_interval=interval,
        eye_error_raw=float(np.linalg.norm(eye-gt_eye)),eye_only_direction_change_deg=float(angle_deg(truth,target-gt_eye)),
        raw_norm_is_calibrated_confidence=False,psi_is_independent_head_pose=False,
        direction_error=dict(S2=float(angle_deg(s2,truth)),W1_W2=float(angle_deg(g,truth)),
            equal=float(angle_deg(unit(dirs.sum(0)),truth))),
        per_view=list(by_camera.values()),w2_halfwidth=theta,gt_angles_relative_W1=angular(truth,g),
        oracle=dict(uses_test_GT=True,not_inference=True,weights=best.x,
            error_deg=float(angle_deg(unit(best.x@dirs),truth)),note='Numerical optimum over nonnegative convex weights, not a proved global bound'),
        label_noise=dict(eye_reprojection_px=gt['eye_3d']['reprojection_error_px'],target_reprojection_px=gt['target_3d']['reprojection_error_px']),
        arrow_world_length=.9*scale,arrow_note='Shared illustrative length, not predicted target distance. Arrows at image boundary are clipped.')
    atomic_json(OUT/'diagnostic.json',clean(result))
    cards=[]
    for i,v in enumerate(row['views']):
        name=v['camera'];orig=Image.open(v['image']).convert('RGB')
        image=np.asarray(orig.resize((1200,900),Image.Resampling.LANCZOS))
        K=np.array(v['K'],float);K[0]*=1200/v['width'];K[1]*=900/v['height']
        dist=np.array(v.get('distortion',[0]*5));RT=np.array(v['RT'],float)
        base=cv2.undistort(image,K,dist,None,K)
        bb=v.get('head_bbox_xyxy');detail=by_camera.get(name)
        crop_html=''
        if bb:
            x0,y0,x1,y1=bb;pad=.15*max(x1-x0,y1-y0)
            crop=orig.crop((max(0,int(x0-pad)),max(0,int(y0-pad)),min(orig.width,int(x1+pad)),min(orig.height,int(y1+pad))))
            crop.save(OUT/(name+'_head.jpg'),quality=96)
            crop_html=f'<img class="head" src="{name}_head.jpg" title="原图头部裁剪；无增强"><p>原始头框 {x1-x0}×{y1-y0}px；此裁剪含15%边缘，供审查，不代表GaT精确输入。</p>'
            pts=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)*[1200/v['width'],900/v['height']]
            poly=cv2.undistortPoints(pts[:,None],K,dist,P=K)[:,0]
            cv2.polylines(base,[np.rint(poly).astype(np.int32)],True,(245,245,245),2,cv2.LINE_AA)
        for mode in ['own','all']:
            canvas=base.copy()
            active={name:detail['direction_world']} if mode=='own' and detail else {}
            if mode=='all':active={k:d['direction_world'] for k,d in by_camera.items()}
            ray(canvas,eye,s2,result['arrow_world_length'],K,RT,COL['S2'],3,True)
            for key,value in active.items():ray(canvas,eye,np.array(value),result['arrow_world_length'],K,RT,COL[key],4)
            ray(canvas,eye,g,result['arrow_world_length'],K,RT,COL['W1/W2'],5)
            ray(canvas,eye,truth,float(np.linalg.norm(target-eye)),K,RT,COL['GT direction'],4,True)
            marker(canvas,eye,K,RT,'#ffffff',cv2.MARKER_TILTED_CROSS)
            marker(canvas,target,K,RT,COL['GT direction'],cv2.MARKER_DIAMOND)
            if lab['location_valid'][i]:
                uv=np.array(lab['uv'][i])*[1200,900]
                cv2.drawMarker(canvas,tuple(np.rint(uv).astype(int)),(255,235,20),cv2.MARKER_CROSS,22,3,cv2.LINE_AA)
            panel=Image.new('RGB',(1200,1030),'#111827');panel.paste(Image.fromarray(canvas),(0,130));draw=ImageDraw.Draw(panel)
            draw.text((20,12),f'{name} | '+('OWN direction' if mode=='own' else 'ALL four directions projected'),font=font(25),fill='white')
            info=(f'raw norm={detail["raw_norm"]:.3f} | W1/W2 weight={detail["alpha"]:.1%} | S2 weight={detail["s2_alpha"]:.1%} | error={detail["error_deg"]:.1f} deg'
                  if detail else 'No target head box -> no GaT prediction / fusion weight')
            draw.text((20,50),info,font=font(22),fill='white')
            draw.text((20,88),'Red: W1/W2 fused | Gray dashed: S2 | Green dashed: GT direction | Yellow +: 2D GT',font=font(21),fill='#d7dce7')
            panel.save(OUT/(name+'_'+mode+'.jpg'),quality=94)
        info_cn=(f'向量长度 {detail["raw_norm"]:.3f} · W1/W2权重 {detail["alpha"]:.1%} · S2权重 {detail["s2_alpha"]:.1%} · 方向误差 {detail["error_deg"]:.1f}°'
                 if detail else '没有目标头框，不运行GaT、不参与方向融合；仍可观察其他方向在此相机的投影。')
        cards.append(f'<section><h2>{name}</h2><p>{info_cn}</p><div class="imgs"><a href="{name}_own.jpg"><img src="{name}_own.jpg" alt="{name} 本视角方向"></a><a href="{name}_all.jpg"><img src="{name}_all.jpg" alt="{name} 全部方向"></a></div>{crop_html}</section>')
    montage=Image.new('RGB',(1360,460),'#111827');md=ImageDraw.Draw(montage)
    for j,detail in enumerate(by_camera.values()):
        name=detail['camera'];crop=Image.open(OUT/(name+'_head.jpg'));crop.thumbnail((310,310))
        x=j*340;montage.paste(crop,(x+(340-crop.width)//2,20))
        md.text((x+15,345),name+' | error %.1f deg'%detail['error_deg'],fill='white',font=font(24))
        md.text((x+15,382),'norm %.3f'%detail['raw_norm'],fill='white',font=font(24))
        md.text((x+15,417),'W1/W2 weight %.1f%%'%(100*detail['alpha']),fill='white',font=font(24))
    montage.save(OUT/'head_comparison.jpg',quality=95)
    fig,ax=plt.subplots(figsize=(9,7))
    for name,d in by_camera.items():
        x,y=angular(d['direction_world'],g);ax.scatter(x,y,c=COL[name],s=100);ax.annotate(name,(x,y),xytext=(5,6),textcoords='offset points')
    for name,d,marker_ in [('W1/W2',g,'+'),('S2',s2,'x'),('GT direction',truth,'*')]:
        x,y=angular(d,g);ax.scatter(x,y,c=COL[name],s=180,marker=marker_);ax.annotate(name,(x,y),xytext=(5,-16 if name=='S2' else 7),textcoords='offset points')
    for half,color,label in [(12,'#344054','fixed +/-12 deg'),(theta,'#a0a5af',f'W2 +/-{theta:.2f} deg')]:
        ax.add_patch(Rectangle((-half,-half),2*half,2*half,fill=False,linestyle='--',edgecolor=color,label=label))
    ax.set(xlabel='Horizontal angle relative to W1/W2 (deg)',ylabel='Vertical angle relative to W1/W2 (deg)',title='Direction evidence and cone support (not target depth)')
    ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(loc='upper left');fig.tight_layout();fig.savefig(OUT/'angles.png',dpi=160);plt.close(fig)
    rows=''.join(f'<tr><td>{k}</td><td>{d["raw_norm"]:.3f}</td><td>{d["psi_deg"]:.1f}°</td><td>{d["s2_alpha"]:.1%}</td><td>{d["alpha"]:.1%}</td><td>{d["error_deg"]:.1f}°</td><td>{d["leave_out_error_deg"]:.1f}°</td></tr>' for k,d in by_camera.items())
    legends=' '.join(f'<span style="border-bottom:4px solid {c};margin-right:16px">{k}</span>' for k,c in COL.items())
    header=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kitchen 0058 · GaT逐视角方向审查</title><style>
body{{font:16px/1.65 system-ui,sans-serif;color:#182235;background:#f3f5f9;max-width:1540px;margin:auto;padding:28px}}
section,.box{{padding:20px;background:white;border:1px solid #dce2ec;border-radius:12px;margin:20px 0}}
h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border-bottom:1px solid #dae0ea;text-align:right}}td:first-child,th:first-child{{text-align:left}}
.imgs{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}img{{max-width:100%}}.head{{height:230px;width:auto;margin-top:15px}}a{{color:#275eaf}}.angle{{max-width:800px;width:100%}}
@media(max-width:900px){{.imgs{{grid-template-columns:1fr}}body{{padding:12px}}table{{font-size:13px}}}}</style>
<h1>Kitchen / 07_14_01 / 0058 · 逐视角 GaT 诊断</h1>
<p>只读取冻结缓存、相机标定和既有方向；未训练、未修改权重。GT仅用于诊断。</p>
<div class="box"><strong>结论：</strong>没有一个单视角方向特别准确；W1/W2融合20.0°优于四个单视角（22.2°–36.9°）。
去掉Cam2后为16.5°，去掉Cam5后为17.9°，权重仍有改善空间，但不能仅据此认定全部问题都是融合。
S2为23.0°；GT事后最优非负权重的数值优化约12.6°（不用于预测）。<br>
<strong>版本：</strong>原coverage review是S2；W1使用新的平滑权重，W2保持同一方向、只改视锥。<br>
<strong>眼点：</strong>本例回退头框近似，误差{result['eye_error_raw']:.2f} raw；换GT眼点仅使目标方向改变{result['eye_only_direction_change_deg']:.2f}°，不是主要方向误差来源。</div>
<div class="box"><img src="head_comparison.jpg" alt="四个有效头部视角的原始图像质量对照"><p>Cam2较接近正面，但本例误差仍大于Cam1和Cam3；正面程度不能单独充当准确率。</p></div>
<table><thead><tr><th>视角</th><th>原始长度</th><th>ψ</th><th>S2权重</th><th>W1/W2权重</th><th>单视角误差</th><th>移除此视角后</th></tr></thead><tbody>{rows}</tbody></table>
<p>“移除后”保留其他权重比例并重新归一化。ψ是预测视线与“眼点→相机”的夹角，不是独立测得的头部姿态；原始长度不是已校准置信度。所有误差参考“输入眼点→3D目标GT”。</p>
<div class="box"><img class="angle" src="angles.png"><p>固定横纵±12°方形视锥仍排除本例GT方向（约−15.4°、−13.4°）；W2的±{theta:.2f}°包含它。扩大视锥不等于候选覆盖更好。注意12°是横纵半宽，不是12°全开角，也不是圆锥。</p></div>
<p>{legends}</p><p>每个相机左图：本相机方向＋融合＋GT；右图：四个单视角方向都投影到同一画面。白色框/叉：头框/输入眼点。绿色菱形：3D GT重投影；黄色十字：独立2D GT。两者存在标注/三角化误差，不强行对齐。</p>
<p>各预测方向使用相同的示意世界长度{result['arrow_world_length']:.1f} raw，不是预测目标距离。出框线段裁剪，箭头只表示方向；红线端点不是最终gaze点。绿线延伸至GT。图像和头框按标定去畸变；头部裁剪保留原图内容，不做清晰化。</p>'''
    footer='<p><a href="diagnostic.json">数值与复核数据</a> · <a href="../../index.html">原coverage review</a></p></html>'
    (OUT/'index.html').write_text(header+''.join(cards)+footer,encoding='utf8')
    atomic_json(OUT/'done.json',dict(status='complete',training=False,source_sha256=file_hash(Path(__file__)),case=SID,images=18))
    print(json.dumps(clean(result),ensure_ascii=False,indent=2));print('REVIEW',OUT)
if __name__=='__main__':main()
