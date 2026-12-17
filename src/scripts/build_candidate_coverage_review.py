"""Frozen S2 coverage review; server only. Diagnostic selection never changes inference."""
import sys,json,html,shutil,hashlib
from pathlib import Path
import numpy as np
import torch,cv2
from PIL import Image
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
import plotly.graph_objects as go
from cvgte import error_decomposition_v1 as ed
from cvgte.training import read_jsonl,atomic_json,file_hash,seed_everything
from cvgte.model import RayMarchingDecoder
from cvgte.geometry import unit
OUT=ROOT/'outputs/candidate_coverage_review_v1'
COL={'eye':'#c026d3','gt':'#e11d48','mean':'#16a34a','peak':'#f59e0b','nearest':'#0891b2','direction':'#7c3aed'}
ROLES={'best':'最低最终误差','median':'接近中位误差','worst':'最高最终误差','outside':'GT在视锥外','sparse':'锥内但GT附近无候选','ranking':'有覆盖但最终误差高'}
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float):return x if np.isfinite(x) else None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    return x
def select():
    selected=[]
    for fold in ed.FOLDS:
        rows=[r for r in read_jsonl(ed.OUT/fold/'records.jsonl') if r['split']=='test' and r['target_gt_valid']]
        err=lambda r:r['prediction']['S2_siglip512']['mean_error']
        med=float(np.median([err(r) for r in rows]))
        groups=[
          ('best',sorted(rows,key=err)),
          ('median',sorted(rows,key=lambda r:abs(err(r)-med))),
          ('worst',sorted(rows,key=err,reverse=True)),
          ('outside',sorted([r for r in rows if not r['in_square_cone']],key=lambda r:r['nearest_usable_normalized'],reverse=True)),
          ('sparse',sorted([r for r in rows if r['in_continuous_support'] and r['near_count']['0.05']==0],key=lambda r:r['nearest_usable_normalized'],reverse=True)),
          ('ranking',sorted([r for r in rows if r['near_count']['0.05']>0],key=err,reverse=True))]
        used=set()
        for role,choices in groups:
            r=next((r for r in choices if r['sample_id'] not in used),None)
            if r is None:raise RuntimeError((fold,role,'no eligible unique sample'))
            used.add(r['sample_id'])
            selected.append(dict(fold=fold,role=role,label=ROLES[role],sample_id=r['sample_id'],record=r))
    return selected
def basis(direction):
    d=unit(direction);ref=np.array([0,1.,0]) if abs(d[1])<=.99 else np.array([1.,0,0])
    right=unit(np.cross(d,ref));up=unit(np.cross(right,d))
    return d,right,up
def angles(vec,d,right,up):
    vec=np.atleast_2d(vec);f=vec@d
    return np.degrees(np.stack([np.arctan2(vec@right,f),np.arctan2(vec@up,f)],-1))
def line3(fig,points,name,color,width=2,dash=None,visible=True):
    p=np.asarray(points,float)
    fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',name=name,
                  line=dict(color=color,width=width,dash=dash),visible=visible,hoverinfo='name'))
def scatter3(fig,pt,name,color,symbol='circle',size=7):
    p=np.atleast_2d(pt)
    fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',name=name,
        marker=dict(color=color,size=size,symbol=symbol,line=dict(color='#111827',width=1)),
        hovertemplate=name+'<br>X %{x:.2f} Y %{y:.2f} Z %{z:.2f}<extra></extra>'))
def rgb_view(row,v,path):
    im=np.asarray(Image.open(v['image']).convert('RGB').resize((800,600)))
    K=np.array(v['K'],float);K[0]*=800/v['width'];K[1]*=600/v['height']
    distortion=np.asarray(v.get('distortion',[0]*5),float)
    im=cv2.undistort(im,K,distortion,None,K)
    Image.fromarray(im).save(path,quality=88)
    box=v['head_bbox_xyxy'];poly=None
    if box:
        x0,y0,x1,y1=box
        pts=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)
        pts[:,0]*=800/v['width'];pts[:,1]*=600/v['height']
        poly=cv2.undistortPoints(pts.reshape(-1,1,2),K,distortion,P=K).reshape(-1,2)/[800,600]
    return clean(poly)
def project(a,pts):
    pts=np.atleast_2d(pts)
    cam=np.einsum('vij,qj->vqi',a['RT'][:,:,:3],pts)+a['RT'][:,:,3][:,None]
    h=np.einsum('vij,vqj->vqi',a['K'],cam)
    with np.errstate(divide='ignore',invalid='ignore'):uv=h[:,:,:2]/h[:,:,2:]
    uv/=a['image_hw'][:,None,::-1]
    return uv,cam[:,:,2]
def create_case(sel,row,a,inp,pred,q,gt,gt_eye,lab):
    sid=sel['sample_id'];key=sid.replace('/','__');directory=OUT/'cases'/key;directory.mkdir(parents=True,exist_ok=True)
    pts=inp['query_xyz_m'][0].cpu().numpy().astype(float)
    prob=pred['probabilities'][0].cpu().numpy().astype(float);prob/=prob.sum()
    valid=pred['valid'][0].any(0).cpu().numpy()
    target=q['full'][0].cpu().numpy().astype(float);pure=q['pure2d'][0].cpu().numpy().astype(float)
    roi=q['region'][0].cpu().numpy()
    mean=pred['gaze_xyz_m'][0].cpu().numpy().astype(float)
    eye=np.asarray(a['eye_xyz_m'],float);d,right,up=basis(a['direction_world'])
    lo,hi=map(float,a['distance_interval_m']);scale=float(a['scene_scale_m']);rays=np.asarray(a['rays_world'],float)
    distance=np.linalg.norm(pts-gt,axis=-1);nearest=int(np.where(valid,distance,np.inf).argmin());peak=int(prob.argmax())
    replay=float(np.max(np.abs(mean-sel['record']['prediction']['S2_siglip512']['mean_xyz'])))
    assert replay<.005,(sid,replay)
    assert np.isclose(prob.sum(),1) and np.isclose(target.sum(),1)
    depth=np.linalg.norm(pts-eye,axis=-1);gt_depth=float(np.linalg.norm(gt-eye))
    ray_t=np.clip(rays@(gt-eye),lo,hi);ray_foot=eye+rays*ray_t[:,None]
    ray_dist=np.linalg.norm(ray_foot-gt,axis=-1);best_ray=int(ray_dist.argmin())
    ray_min_angle=float(np.degrees(np.arccos(np.clip((rays@unit(gt-eye)).max(),-1,1))))
    tang=np.tan(np.deg2rad(12));edges=[]
    for b in np.linspace(-tang,tang,25):edges.append([-tang,b])
    for b in np.linspace(-tang,tang,25):edges.append([b,tang])
    for b in np.linspace(tang,-tang,25):edges.append([tang,b])
    for b in np.linspace(tang,-tang,25):edges.append([b,-tang])
    edge_rays=unit(np.array([d+h*right+v*up for h,v in edges]))
    boundary=np.vstack([eye+hi*edge_rays,eye+hi*edge_rays[:1]])
    near_boundary=np.vstack([eye+lo*edge_rays,eye+lo*edge_rays[:1]])
    ray_segments=np.array([p for ray in rays for p in [eye+lo*ray,eye+hi*ray,[np.nan]*3]])
    with np.load(row['cache_path']) as cache:cloud=cache['proposal_cloud'].copy()
    context=np.concatenate([pts,gt[None],eye[None]])
    lower=context.min(0)-scale*.12;upper=context.max(0)+scale*.12
    cloud=cloud[np.isfinite(cloud).all(-1)&(cloud>=lower).all(-1)&(cloud<=upper).all(-1)]
    if len(cloud)>4500:cloud=cloud[np.linspace(0,len(cloud)-1,4500,dtype=int)]
    fig=go.Figure()
    if len(cloud):fig.add_trace(go.Scatter3d(x=cloud[:,0],y=cloud[:,1],z=cloud[:,2],mode='markers',name='Pi3X场景点（仅显示裁剪）',marker=dict(size=1,color='#94a3b8',opacity=.22),hoverinfo='skip'))
    line3(fig,ray_segments,'实际25条采样射线','#3b82f6',1)
    line3(fig,boundary,'±12°方形视锥：P95远边界','#64748b',3)
    line3(fig,near_boundary,'采样近边界','#64748b',2,visible='legendonly')
    for k in [0,24,49,74]:
        line3(fig,np.vstack([eye,eye+hi*edge_rays[k]]),'视锥边缘'+str(k),'#64748b',1,visible=True)
        fig.data[-1].showlegend=False
    line3(fig,np.vstack([eye,eye+d*hi]),'中心预测方向',COL['direction'],6)
    line3(fig,np.vstack([eye,gt]),'输入眼点→GT目标',COL['gt'],4,'dash')
    custom=np.stack([np.arange(len(pts)),np.arange(len(pts))//48,depth,prob,pure,target,roi,valid],-1)
    index_candidates=len(fig.data)
    fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',name='1200个候选（颜色=预测概率）',
        marker=dict(size=3.5,color=prob,colorscale='Viridis',opacity=.75,showscale=True,colorbar=dict(title='预测 p',len=.55,x=1.0)),
        customdata=custom,hovertemplate='点%{customdata[0]:.0f} / 射线%{customdata[1]:.0f}<br>距离眼点%{customdata[2]:.2f}<br>预测p=%{customdata[3]:.5f}<br>纯2D监督=%{customdata[4]:.5f}<br>当前监督=%{customdata[5]:.5f}<br>ROI=%{customdata[6]:.0f} 可用=%{customdata[7]:.0f}<extra></extra>'))
    scatter3(fig,eye,'输入眼点',COL['eye'],'diamond')
    if gt_eye is not None:scatter3(fig,gt_eye,'眼点GT（仅评估）','#111827','diamond-open')
    scatter3(fig,gt,'GT目标',COL['gt'],'cross',10)
    scatter3(fig,mean,'最终输出：全局平均',COL['mean'],'circle',9)
    scatter3(fig,pts[peak],'最大概率候选',COL['peak'],'diamond',8)
    scatter3(fig,pts[nearest],'离GT最近的可用候选',COL['nearest'],'square',8)
    scatter3(fig,ray_foot[best_ray],'最近射线足点（未必采样）','#334155','x',6)
    line3(fig,np.vstack([gt,ray_foot[best_ray]]),'GT到最近连续射线','#334155',3,'dash')
    cams=np.array([-rt[:,:3].T@rt[:,3] for rt in a['RT']])
    fig.add_trace(go.Scatter3d(x=cams[:,0],y=cams[:,1],z=cams[:,2],mode='markers+text',name='相机中心',
        text=['C'+str(i+1) for i in range(6)],marker=dict(size=4,color='#475569'),visible='legendonly'))
    fig.update_layout(template='plotly_white',height=680,margin=dict(l=0,r=35,t=20,b=0),
        scene=dict(aspectmode='data',xaxis=dict(title='X raw'),yaxis=dict(title='Y raw'),zaxis=dict(title='Z raw'),
                   camera=dict(eye=dict(x=1.5,y=-1.8,z=1.2))),
        legend=dict(orientation='h',y=-.01,font=dict(size=12)))
    tags=[('gt',gt),('mean',mean),('peak',pts[peak]),('nearest',pts[nearest]),('eye',eye)]
    angle_info={k:angles(v-eye,d,right,up)[0] for k,v in tags if k!='eye'}
    axisang=angles(rays,d,right,up)
    angle_fig=go.Figure()
    angle_fig.add_trace(go.Scatter(x=axisang[:,0],y=axisang[:,1],mode='markers+text',text=[str(i) for i in range(25)],
        textposition='top center',name='25条射线的方向',marker=dict(color='#3b82f6',size=7)))
    angle_fig.add_trace(go.Scatter(x=[-12,12,12,-12,-12],y=[-12,-12,12,12,-12],mode='lines',name='连续方形视锥边界',line=dict(color='#64748b')))
    angle_fig.add_trace(go.Scatter(x=[0],y=[0],mode='markers',name='中心方向',marker=dict(color=COL['direction'],size=11,symbol='cross')))
    for k,v in angle_info.items():
        angle_fig.add_trace(go.Scatter(x=[v[0]],y=[v[1]],mode='markers',name={'gt':'GT方向','mean':'最终输出方向','peak':'峰值方向','nearest':'最近候选方向'}[k],marker=dict(color=COL[k],size=11,symbol='x' if k=='gt' else 'diamond')))
    maxangle=max(15,float(np.max(np.abs(np.array(list(angle_info.values())))))*1.1)
    angle_fig.update_layout(template='plotly_white',height=435,margin=dict(l=60,r=15,t=25,b=60),
        xaxis=dict(title='相对中心方向：水平角 (°)',range=[-maxangle,maxangle]),
        yaxis=dict(title='相对中心方向：竖直角 (°)',scaleanchor='x',scaleratio=1,range=[-maxangle,maxangle]),
        legend=dict(orientation='h',y=-.22,font=dict(size=11)))
    radial=go.Figure()
    radial.add_trace(go.Scatter(x=depth,y=np.arange(1200)//48,mode='markers',name='实际候选',marker=dict(size=4,color=prob,colorscale='Viridis'),customdata=np.arange(1200),
        hovertemplate='点%{customdata}<br>距离 %{x:.2f} / 射线 %{y}<extra></extra>'))
    radial.add_vline(x=gt_depth,line_color=COL['gt'],line_dash='dash',annotation_text='GT距输入眼点')
    radial.add_trace(go.Scatter(x=[ray_t[best_ray]],y=[best_ray],mode='markers',name='最近射线足点',marker=dict(size=12,color='#334155',symbol='x')))
    radial.add_vline(x=lo,line_color='#64748b');radial.add_vline(x=hi,line_color='#64748b')
    radial.update_layout(template='plotly_white',height=435,margin=dict(l=55,r=10,t=25,b=60),
        xaxis=dict(title='距输入眼点的距离 (raw)'),yaxis=dict(title='射线编号',dtick=4))
    xyzmarks=dict(tags)
    allmarks=np.stack(list(xyzmarks.values()));muv,mz=project(a,allmarks)
    puv,pz=project(a,pts)
    end_points=np.vstack([eye,eye+hi*d,gt,eye+hi*rays, boundary])
    lineuv,linez=project(a,end_points)
    views=[]
    for i,v in enumerate(row['views']):
        poly=rgb_view(row,v,directory/(v['camera']+'.jpg'))
        marker={k:dict(uv=muv[i,j],z=mz[i,j]) for j,k in enumerate(xyzmarks)}
        views.append(dict(camera=v['camera'],image=v['camera']+'.jpg',head_polygon=poly,markers=marker,
            label2d=lab['uv'][i] if lab['location_valid'][i] else None,points_uv=puv[i],points_z=pz[i],
            lines_uv=lineuv[i],lines_z=linez[i],
            candidate_in_image=((puv[i]>=0)&(puv[i]<=1)).all(-1)&(pz[i]>0)))
    info=dict(sample_id=sid,scene=sel['fold'],role=sel['role'],label=sel['label'],eye_method=row.get('eye_method'),
        final_error=float(np.linalg.norm(mean-gt)),nearest_error=float(distance[nearest]),peak_error=float(distance[peak]),
        nearest_ray_distance=float(ray_dist[best_ray]),nearest_ray_angle=ray_min_angle,best_ray_index=best_ray,
        center_angle=float(np.degrees(np.arccos(np.clip(unit(gt-eye)@d,-1,1)))),gt_horizontal_angle=float(angle_info['gt'][0]),
        gt_vertical_angle=float(angle_info['gt'][1]),eye_error=None if gt_eye is None else float(np.linalg.norm(eye-gt_eye)),
        scale=scale,radius_5pct=scale*.05,interval=[lo,hi],gt_depth=gt_depth,
        covered_5pct=bool(sel['record']['near_count']['0.05']),cone_in=sel['record']['in_square_cone'],
        near_count=sel['record']['near_count']['0.05'],roi_count=int(roi.sum()),roi_near_count=int(((distance<=.05*scale)&roi&valid).sum()),
        peak_index=peak,nearest_index=nearest,usable=int(valid.sum()),replay_difference=replay,
        template_sha256=file_hash(Path(__file__).with_name('candidate_coverage_case.html')),
        eye_gt_note='GT direction is input eye -> target GT; it includes input-eye error; true eye GT is display-only.')
    raw=dict(info=info,eye=eye,direction=d,rays=rays,points=pts,probabilities=prob,gt2d_distribution=pure,
        full_target_distribution=target,roi=roi,candidate_valid=valid,gt=gt,gt_eye=gt_eye,mean=mean,
        views=views,colors=COL,candidate_trace=index_candidates)
    atomic_json(directory/'data.json',clean(raw))
    snippet=lambda f,div:f.to_html(include_plotlyjs=False,full_html=False,div_id=div,config=dict(displaylogo=False,responsive=True,scrollZoom=True))
    template=Path(__file__).with_name('candidate_coverage_case.html').read_text()
    text=template.replace('__TITLE__',html.escape(sid+' · '+sel['label']))
    text=text.replace('__FIG3D__',snippet(fig,'scene3d')).replace('__ANGLE__',snippet(angle_fig,'angles')).replace('__RADIAL__',snippet(radial,'radial'))
    text=text.replace('__DATA__',json.dumps(clean(raw),ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (directory/'index.html').write_text(text)
    info['page']='cases/'+key+'/index.html';return info
def index_page(cases):
    cards=[]
    for fold in ed.FOLDS:
        cards.append('<h2>'+fold+'</h2><div class="cases">')
        for c in cases:
            if c['scene']!=fold:continue
            cards.append(f'<a class="case" href="{c["page"]}"><img src="cases/{c["sample_id"].replace("/","__")}/Cam1.jpg" loading="lazy"><strong>{c["label"]}</strong><span>{c["sample_id"]}</span><span>最终误差 {c["final_error"]:.2f} · 最近候选 {c["nearest_error"]:.2f} raw</span><span>中心方向误差 {c["center_angle"]:.1f}° · GT'+('在' if c['cone_in'] else '不在')+f'视锥内 · 近GT候选 {c["near_count"]}</span></a>')
        cards.append('</div>')
    return '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>S2候选覆盖审查</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#172033;background:#f5f7fb;margin:0;padding:24px;max-width:1500px;margin:auto}.cases{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.case{background:white;border:1px solid #d9e0ea;border-radius:10px;color:inherit;text-decoration:none;padding:12px;display:grid;gap:3px}.case img{width:100%;aspect-ratio:4/3;object-fit:contain}.case:hover{border-color:#536bba}.case span{font-size:14px}.notes{background:white;padding:18px;border-radius:8px}@media(max-width:900px){.cases{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:550px){.cases{grid-template-columns:1fr}}</style><h1>S2 · 候选覆盖审查</h1><p>4场景 × 6例 · 512×384 SigLIP2 · 冻结seed42 · 不改候选、不训练、不调参</p><div class="notes"><strong>每个案例：</strong>可旋转3D（方向、方形视锥、25条射线、1200候选、最终输出和GT）＋方向角图＋沿射线的距离分布＋6台相机投影。<br><strong>选例：</strong>最低/中位/最高最终误差，以及锥外、锥内稀疏、有覆盖但预测差；每场景依次选取且不重复。极端案例用于诊断，不代表发生频率。<br><strong>单位：</strong>全部为raw；“附近”=输入场景尺度5%。当前沿用A3混合候选（每射线14 uniform＋34表面附近），不是旧Uniform_GT分支。<br><strong>注意：</strong>方形视锥横纵各±12°，并非所有方向都是12°圆锥；3D眼点/目标GT只用于显示和诊断。页面上的ROI是候选集合筛选，不是头框，也不自动等于真实物体区域。</div>'''+''.join(cards)+'''<p><a href="selection.json">完整选例与逐例指标</a> · <a href="README.md">审查说明与ROI解释</a></p></html>'''
@torch.inference_mode()
def main():
    seed_everything(42);OUT.mkdir(parents=True,exist_ok=True);(OUT/'cases').mkdir(exist_ok=True)
    selections=select()
    atomic_json(OUT/'selection_rules.json',dict(diagnostic_only=True,per_scene=6,roles=ROLES,source='error_decomposition_v1/test',radii_scene_fraction=[.01,.02,.05],seed=42,GT_used_for='selection,overlay,metrics only'))
    shutil.copy2(ROOT/'outputs/geometry_compare_4scenes/review/plotly.min.js',OUT/'plotly.min.js')
    gt3={r['sample_id']:r for r in read_jsonl(ed.ds.V2/'evaluation_only.jsonl')};gt2=ed.ds.train_labels()
    cases=[]
    for fold in ed.FOLDS:
        rows={r['sample_id']:r for r in ed.ds.rows_for(fold) if r['split']=='test'}
        c=torch.load(ed.checkpoint(fold,'S2_siglip512'),map_location='cpu',weights_only=True)
        model=RayMarchingDecoder(**c['model_arguments']).cuda().eval();model.load_state_dict(c['state_dict'])
        chosen=[s for s in selections if s['fold']==fold];selectedrows=[rows[s['sample_id']] for s in chosen]
        dataset=ed.ss.Dataset(selectedrows,None,42,ed.ss.VARIANTS['A3_siglip2'])
        dataset.set_epoch(0,False)
        for i,s in enumerate(chosen):
            inp,_,ids=dataset.batch([i],'cuda');pred=model(inp)
            q=ed.target_components(pred,ed.label_batch(gt2,ids,'cuda'))
            lab3=gt3[s['sample_id']];gt=ed.ds.valid_point(lab3['target_3d']);eye_gt=ed.ds.valid_point(lab3.get('eye_3d',{}))
            info=create_case(s,selectedrows[i],ed.ds.scene_input(selectedrows[i],'lookat_psi'),inp,pred,q,gt,eye_gt,gt2[s['sample_id']])
            cases.append(info);print('CASE',len(cases),s['sample_id'],s['role'],flush=True)
            atomic_json(OUT/'progress.json',dict(status='running',done=len(cases),total=len(selections)))
    atomic_json(OUT/'selection.json',cases)
    (OUT/'index.html').write_text(index_page(cases))
    readme="""# S2候选覆盖审查
24例，四场景各6例；仅显示原始冻结S2结果，没有训练、扩大角度或改变采样密度。
每场景选例次序：最低误差、最接近中位误差、最高误差、锥外最近候选归一化距离最大、锥内无5%近GT候选且距离最大、有覆盖且最终误差最大。后续角色跳过已选样本。
3D图可旋转；点击图例隐藏/显示点云、射线和标记；下拉切换候选颜色为预测、GT2D软分布、现行监督或ROI。切换颜色不改变候选和预测。
方向图展示真实25条射线在方形视锥内的角分布，深度图展示每条射线上真实48个候选的距离。虚线GT距离并不表示它属于每条射线。
六视角先用原标定去畸变；头框角点也去畸变；之后显示训练使用的归一化投影。独立2D标签与3D GT重投影用不同标记。画面外/相机后方标记不强行画到边缘。
重建点云仅为上下文，确定性抽样最多4500点并按展示范围裁剪；真实候选1200个全部保留。隐藏点云不影响推理。
## ROI是什么意思？
ROI = Region of Interest（感兴趣区域）。这里不是图像裁剪框，而是一组被监督允许的3D候选。
每视角候选投影与有效2D标注的平方归一化距离 -> softmax(-距离/0.01) -> 有效视角平均，得到s_i。
当s_i > 0.2 * max_j(s_j)，且至少在一视角投影有效，候选进入ROI。0.2是相对峰值阈值，不是保留20%的点、也不是概率大于20%。
现行监督q_i = ROI_i * surface_i / sum(ROI*surface)，其中surface来自最小有效视角绝对深度差的softmax，温度0.05。ROI之外目标概率为0；ROI之内主要按表面距离排名。
所以二维GT决定粗范围，表面几何决定范围内的软概率。ROI用于构造训练监督目标，不是推理时偷偷使用GT筛选候选。页面的GT目标/ROI仅是离线诊断。
## 解释边界
方向误差用输入估计眼点→目标GT计算，混有眼点定位误差；有眼点GT时另显示参考。GT标签虽官方标为有效仍可能有误差；极端样本不能自动视为模型错误或用于调参。
最近候选不是加权平均输出误差的下界。全局均值可能落在点间，甚至不在单个候选表面上。
"""
    (OUT/'README.md').write_text(readme)
    atomic_json(OUT/'done.json',dict(status='complete',cases=len(cases),max_replay_difference=max(c['replay_difference'] for c in cases),source_sha256=file_hash(Path(__file__)),selection_sha256=file_hash(OUT/'selection.json'),training=False))
    print('COMPLETE',OUT,flush=True)
if __name__=='__main__':main()
