"""W5 frozen-result review. CPU only; no training and no inference changes."""
import sys,json,html,hashlib,datetime
from pathlib import Path
import numpy as np
import torch,cv2
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from build_candidate_coverage_review import clean,basis,angles,line3,scatter3,rgb_view,project
from cvgte import direction_swap_experiment as ds
from cvgte.error_decomposition_v1 import target_components,label_batch
from cvgte.model import camera_project,sample_maps
from cvgte.training import read_jsonl,atomic_json,file_hash
OUT=ROOT/'outputs/W5_surface_review_v1'
SOURCE=ROOT/'outputs/W5_surface_wse_s2_v1'
FOLDS=('Commons','Kitchen','Lab','Shop')
COL={'eye':'#c026d3','gt':'#e11d48','mean':'#16a34a','peak':'#f59e0b','nearest':'#0891b2','direction':'#7c3aed','w1':'#2563eb','w2':'#a21caf'}
NAMES={'eye':'输入眼点','gt':'3D GT','mean':'W5全局平均','peak':'W5最大概率点','nearest':'最近GT候选','w1':'W1全局平均','w2':'W2全局平均'}
ROLES={'best':'W5最低误差','median':'W5中位误差','worst':'W5最高误差','improved':'相对W2改善最多','regressed':'相对W2退步最多','uncovered':'GT附近没有候选','ranking':'有覆盖但预测较差','abstained':'空表面：拒绝定位'}
def readmap(p):return {r['sample_id']:r for r in read_jsonl(p)}
def run_dir(f):return SOURCE/f/'seed42/W5'
def predictions(f):
 e=run_dir(f)/'evaluation'
 return {'mean':readmap(e/'predictions_global_mean.jsonl'),'peak':readmap(e/'predictions_argmax.jsonl'),
 'w1':readmap(ROOT/'outputs/W1_smooth_direction_s2_v1'/f/'evaluation/predictions_W1.jsonl'),
 'w2':readmap(ROOT/'outputs/W2_adaptive_cone_s2_v1'/f/'evaluation/predictions_W2.jsonl')}
def select(f,p):
 cov=readmap(ROOT/'outputs/surface_wse_v1'/f/'records.jsonl')
 rows=[r for r in p['mean'].values() if r.get('distance_3d') is not None and r['status']=='predicted']
 e=lambda r:r['distance_3d'];diff=lambda r:e(r)-p['w2'][r['sample_id']]['distance_3d']
 med=float(np.median([e(r) for r in rows]));covered=lambda r:cov[r['sample_id']]['variants']['adaptive_W2']['supported']['covered5']
 groups=[('best',sorted(rows,key=e)),('median',sorted(rows,key=lambda r:abs(e(r)-med))),('worst',sorted(rows,key=e,reverse=True)),
 ('improved',sorted(rows,key=diff)),('regressed',sorted(rows,key=diff,reverse=True)),
 ('uncovered',sorted([r for r in rows if not covered(r)],key=lambda r:cov[r['sample_id']]['variants']['adaptive_W2']['supported']['nearest_scale'],reverse=True)),
 ('ranking',sorted([r for r in rows if covered(r)],key=e,reverse=True))]
 used=set();out=[]
 for role,choices in groups:
  record=next((r for r in choices if r['sample_id'] not in used),None)
  if record is None:raise ValueError((f,role,'no unique case'))
  used.add(record['sample_id']);out.append(dict(fold=f,role=role,label=ROLES[role],sample_id=record['sample_id']))
 for r in p['mean'].values():
  if r['status']=='abstained':out.append(dict(fold=f,role='abstained',label=ROLES['abstained'],sample_id=r['sample_id']))
 return out
def boundary(eye,d,right,up,theta,lo,hi):
 t=np.tan(np.deg2rad(theta))
 pairs=[[-t,v] for v in np.linspace(-t,t,20)]+[[v,t] for v in np.linspace(-t,t,20)]+[[t,v] for v in np.linspace(t,-t,20)]+[[v,-t] for v in np.linspace(t,-t,20)]
 rr=np.array([d+x*right+y*up for x,y in pairs]);rr/=np.linalg.norm(rr,axis=1,keepdims=True)
 return np.vstack([eye+hi*rr,eye+hi*rr[:1]]),np.vstack([eye+lo*rr,eye+lo*rr[:1]]),rr
def stats(rec):
 vals=[v['distance_2d'] for v in rec['views'] if v.get('distance_2d') is not None]
 return dict(error3d=rec.get('distance_3d'),error2d=float(np.mean(vals)) if vals else None,n2d=len(vals),angle=rec.get('angle_degrees'),xyz=rec.get('gaze_xyz'))
@torch.inference_mode()
def create(sel,row,audit,preds,label3,label2):
 sid=sel['sample_id'];key=sid.replace('/','__');out=OUT/'cases'/key;out.mkdir(parents=True,exist_ok=True)
 rec=preds['mean'][sid];abstained=rec['status']=='abstained'
 with np.load(row['cache_path']) as z:
  a={k:z[k].copy() for k in ['K','RT','image_hw','eye_xyz_m','distance_interval_m','scene_scale_m','depth_m','depth_valid']};cloud=z['proposal_cloud'].copy()
 eye=a['eye_xyz_m'].astype(float);d,right,up=basis(np.array(audit['direction']))
 lo,hi=map(float,a['distance_interval_m']);scale=float(a['scene_scale_m']);theta=float(audit['theta'])
 gt=ds.valid_point(label3.get('target_3d',{}));eye_gt=ds.valid_point(label3.get('eye_3d',{}))
 cpath=SOURCE/sel['fold']/'candidates'/(key+'.npz')
 with np.load(cpath) as z:pts=z['points'].copy();indices=z['source_indices'].copy();supported=z['depth_supported'].copy()
 assert file_hash(cpath)==audit['candidate_sha256'] and np.array_equal(pts,cloud[indices])
 n=len(pts);p=np.zeros(n);valid=np.zeros((6,n),bool);pure=p.copy();q=p.copy();roi=np.zeros(n,bool);qvalid=False;replay=0.
 if not abstained:
  with np.load(run_dir(sel['fold'])/'evaluation/probabilities'/(key+'.npz')) as z:
   assert np.array_equal(z['points'],pts)
   p=z['probabilities'].copy();valid=z['valid'].copy()
  assert valid.shape==(6,n) and np.array_equal(valid.any(0),supported)
  assert np.isclose(p.sum(),1,atol=2e-6) and (p>=0).all() and (p[~valid.any(0)]==0).all()
  t={k:torch.from_numpy(a[k])[None] for k in ['K','RT','image_hw','depth_m','scene_scale_m']}
  uv,z,_=camera_project(torch.from_numpy(pts)[None],t['K'],t['RT'],t['image_hw']);uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.)
  surface=sample_maps(t['depth_m'].unsqueeze(2),uv).squeeze(-1);vv=torch.from_numpy(valid)[None]
  delta=torch.where(vv,(surface-z)/t['scene_scale_m'][:,None,None],torch.zeros_like(surface))
  qc=target_components(dict(uv=uv,delta=delta,valid=vv),label_batch({sid:label2},[sid],'cpu'))
  pure=qc['pure2d'][0].numpy();q=qc['full'][0].numpy();roi=qc['region'][0].numpy();qvalid=bool(qc['valid'][0])
  if qvalid:assert np.isclose(q.sum(),1,atol=2e-6)
  mean=np.asarray(rec['gaze_xyz']);replay=float(np.max(np.abs(mean-(p.astype(float)[:,None]*pts).sum(0))));assert replay<.005,(sid,replay)
  peak=int(p.argmax());assert np.allclose(pts[peak],preds['peak'][sid]['gaze_xyz'],atol=.0001)
 else:
  assert n==0 and not audit['usable']
  mean=None;peak=None
 distances=np.linalg.norm(pts-gt,axis=1) if gt is not None else np.full(n,np.nan)
 nearest=int(np.where(valid.any(0),distances,np.inf).argmin()) if n and gt is not None and valid.any() else None
 near=(distances<=scale*.05)&valid.any(0);depth=np.linalg.norm(pts-eye,axis=1)
 marks={'eye':eye}
 if gt is not None:marks['gt']=gt
 if mean is not None:marks.update(mean=mean,peak=pts[peak])
 if nearest is not None:marks['nearest']=pts[nearest]
 for k in ['w1','w2']:
  if preds[k][sid].get('gaze_xyz') is not None:marks[k]=np.array(preds[k][sid]['gaze_xyz'])
 far,close,rr=boundary(eye,d,right,up,theta,lo,hi)
 context=np.vstack([pts,*[v[None] for v in marks.values()],far])
 lower=context.min(0)-scale*.1;upper=context.max(0)+scale*.1
 cc=cloud[np.isfinite(cloud).all(-1)&(cloud>=lower).all(-1)&(cloud<=upper).all(-1)]
 context_count=len(cc)
 if len(cc)>6000:cc=cc[np.linspace(0,len(cc)-1,6000,dtype=int)]
 fig=go.Figure()
 if len(cc):fig.add_trace(go.Scatter3d(x=cc[:,0],y=cc[:,1],z=cc[:,2],mode='markers',name='Pi3X上下文（展示抽样）',marker=dict(size=1.4,color='#94a3b8',opacity=.23),hoverinfo='skip'))
 line3(fig,far,f'W5方形视锥 ±{theta:.2f}°','#64748b',3);line3(fig,close,'距离近边界','#64748b',2,visible='legendonly')
 for j in [0,19,39,59]:
  line3(fig,np.vstack([eye,eye+hi*rr[j]]),'视锥边缘','#64748b',1);fig.data[-1].showlegend=False
 line3(fig,np.vstack([eye,eye+hi*d]),'W1/W2/W5共用中心方向',COL['direction'],5)
 if gt is not None:line3(fig,np.vstack([eye,gt]),'输入眼点→3D GT',COL['gt'],4,'dash')
 trace=None
 if n:
  trace=len(fig.data);custom=np.stack([np.arange(n),depth,p,pure,q,roi,valid.any(0)],-1)
  fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',name=f'全部{n}个真实表面候选',marker=dict(size=3.7,color=p,colorscale='Viridis',opacity=.85,cmin=0,cmax=float(max(p.max(),1e-10)),showscale=True,colorbar=dict(title='预测 p',len=.5)),customdata=custom,
   hovertemplate='候选%{customdata[0]:.0f}<br>距眼点 %{customdata[1]:.2f} cm<br>p=%{customdata[2]:.6f}<br>纯GT2D s=%{customdata[3]:.6f}<br>监督q=%{customdata[4]:.6f}<br>ROI=%{customdata[5]:.0f} 有效=%{customdata[6]:.0f}<extra></extra>'))
 for k,v in marks.items():
  scatter3(fig,v,NAMES[k],COL[k],'cross' if k=='gt' else ('diamond' if k in ['peak','eye'] else 'circle'),9 if k in ['gt','mean'] else 7)
  if k in ['w1','w2']:fig.data[-1].visible='legendonly'
 if eye_gt is not None:scatter3(fig,eye_gt,'眼点GT（仅审查）','#111827','diamond-open',6)
 cams=np.array([-rt[:,:3].T@rt[:,3] for rt in a['RT']])
 fig.add_trace(go.Scatter3d(x=cams[:,0],y=cams[:,1],z=cams[:,2],mode='markers+text',text=[f'Cam{i+1}' for i in range(6)],name='相机中心',marker=dict(size=4,color='#475569'),visible='legendonly'))
 fig.update_layout(template='plotly_white',height=720,margin=dict(l=0,r=50,t=15,b=35),scene=dict(aspectmode='data',xaxis=dict(title='X (cm)'),yaxis=dict(title='Y (cm)'),zaxis=dict(title='Z (cm)'),camera=dict(eye=dict(x=1.5,y=-1.8,z=1.2))),legend=dict(orientation='h',y=-.05,font=dict(size=12)))
 ang=go.Figure();aa=angles(pts-eye,d,right,up) if n else np.empty((0,2))
 if n:ang.add_trace(go.Scattergl(x=aa[:,0],y=aa[:,1],mode='markers',name='真实表面候选方向',marker=dict(size=4,color=p,colorscale='Viridis'),customdata=np.arange(n),hovertemplate='点%{customdata}<br>水平%{x:.2f}° 竖直%{y:.2f}°<extra></extra>'))
 for t,c,name in [(12,'#a1aab9','W1固定±12°'),(theta,'#334155',f'W5自适应±{theta:.2f}°')]:ang.add_trace(go.Scatter(x=[-t,t,t,-t,-t],y=[-t,-t,t,t,-t],mode='lines',name=name,line=dict(color=c,dash='dash')))
 angmarks={}
 for k,v in marks.items():
  if k=='eye':continue
  av=angles(v-eye,d,right,up)[0];angmarks[k]=av
  ang.add_trace(go.Scatter(x=[av[0]],y=[av[1]],mode='markers',name=NAMES[k],marker=dict(color=COL[k],size=10,symbol='x' if k=='gt' else 'diamond'),visible='legendonly' if k in ['w1','w2'] else True))
 ang.add_trace(go.Scatter(x=[0],y=[0],mode='markers',name='融合中心方向',marker=dict(size=12,color=COL['direction'],symbol='cross')))
 limit=max(theta*1.15,16.,max([np.max(np.abs(v))*1.08 for v in angmarks.values()]+[0]))
 ang.update_layout(template='plotly_white',height=490,margin=dict(l=55,r=15,t=20,b=70),xaxis=dict(title='相对中心：水平角 (°)',range=[-limit,limit]),yaxis=dict(title='相对中心：竖直角 (°)',range=[-limit,limit],scaleanchor='x',scaleratio=1),legend=dict(orientation='h',y=-.23,font=dict(size=11)))
 radial=make_subplots(specs=[[{'secondary_y':True}]]);bins=np.linspace(lo,hi,33);centers=(bins[:-1]+bins[1:])/2
 radial.add_trace(go.Bar(x=centers,y=np.histogram(depth,bins=bins)[0],name='候选数量',width=np.diff(bins)*.88,marker_color='#cbd5e1'),secondary_y=False)
 for name,v,c in [('预测 p',p,COL['mean']),('训练监督 q',q,'#b45309'),('纯GT2D s',pure,'#2563eb')]:radial.add_trace(go.Scatter(x=centers,y=np.histogram(depth,bins=bins,weights=v)[0],mode='lines+markers',name=name,line=dict(color=c),marker=dict(size=3)),secondary_y=True)
 for k in ['gt','mean','peak']:
  if k in marks:radial.add_vline(x=float(np.linalg.norm(marks[k]-eye)),line_color=COL[k],line_dash='dash',annotation_text=NAMES[k],annotation_position='top left')
 radial.update_xaxes(title_text='距输入眼点的距离 (cm)');radial.update_yaxes(title_text='候选数 / 区间',secondary_y=False);radial.update_yaxes(title_text='概率质量 / 区间',secondary_y=True)
 radial.update_layout(template='plotly_white',height=490,margin=dict(l=55,r=45,t=35,b=70),legend=dict(orientation='h',y=-.23,font=dict(size=11)))
 muv,mz=project(a,np.stack(list(marks.values())));puv,pz=project(a,pts)
 lp=np.vstack([eye,eye+hi*d]+([gt] if gt is not None else []));luv,lz=project(a,lp);buv,bz=project(a,far)
 views=[]
 for i,v in enumerate(row['views']):
  poly=rgb_view(row,v,out/(v['camera']+'.jpg'))
  front=(pz[i]>0)&np.isfinite(puv[i]).all(-1);inside=front&((puv[i]>=0)&(puv[i]<=1)).all(-1)
  mass={k:dict(in_image=float(arr[inside].sum()),outside=float(arr[front&~inside].sum()),behind_or_invalid=float(arr[~front].sum()),total=float(arr.sum())) for k,arr in [('probabilities',p),('gt2d_distribution',pure),('full_target_distribution',q)]}
  views.append(dict(camera=v['camera'],image=v['camera']+'.jpg',head_polygon=poly,markers={k:dict(uv=muv[i,j],z=mz[i,j]) for j,k in enumerate(marks)},label2d=label2['uv'][i] if label2['location_valid'][i] else None,points_uv=puv[i],points_z=pz[i],
   lines_uv=luv[i],lines_z=lz[i],cone_uv=buv[i],cone_z=bz[i],mass=mass,w5_distance2d=None if abstained else rec['views'][i].get('distance_2d'),inout_probability=None if abstained else rec['views'][i].get('inout_probability'),inout_gt=label2['inout'][i] if label2['inout_valid'][i] else None))
 vec=None if gt is None else gt-eye;forward=None if vec is None else vec@d
 cone_in=None if vec is None else bool(forward>0 and abs(vec@right/forward)<=np.tan(np.deg2rad(theta)) and abs(vec@up/forward)<=np.tan(np.deg2rad(theta)))
 info=dict(sample_id=sid,scene=sel['fold'],role=sel['role'],label=sel['label'],abstained=abstained,reason=rec.get('reason'),eye_method=row.get('eye_method','见原缓存'),final_error=rec.get('distance_3d'),peak_error=preds['peak'][sid].get('distance_3d'),nearest_error=None if nearest is None else float(distances[nearest]),
 scale=scale,radius_5pct=scale*.05,interval=[lo,hi],theta=theta,cone_in=cone_in,gt_depth=None if vec is None else float(np.linalg.norm(vec)),candidate_count=n,usable=int(valid.any(0).sum()),near_count=int(near.sum()),
 near_mass={k:float(v[near].sum()) if gt is not None and n else None for k,v in [('prediction',p),('pure2d',pure),('supervision',q)]},roi_count=int(roi.sum()),roi_near_count=int((roi&near).sum()),supervision_valid=qvalid,source_cloud_display=context_count,
 center_angle=None if vec is None else ds.angle_deg(d,vec),gt_angles=angmarks.get('gt'),eye_error=None if eye_gt is None else float(np.linalg.norm(eye-eye_gt)),replay_difference=replay,
 comparison={k:stats(preds[k][sid]) for k in ['w1','w2','mean','peak']},page='cases/'+key+'/index.html',source_candidate_sha256=file_hash(cpath))
 data=clean(dict(info=info,colors=COL,points=pts,probabilities=p,gt2d_distribution=pure,full_target_distribution=q,roi=roi,candidate_valid=valid.any(0),eye=eye,gt=gt,gt_eye=eye_gt,direction=d,mean=mean,views=views,candidate_trace=trace))
 atomic_json(out/'data.json',data)
 snippet=lambda f,div:f.to_html(include_plotlyjs=False,full_html=False,div_id=div,config=dict(displaylogo=False,responsive=True,scrollZoom=True))
 template=Path(__file__).with_name('w5_surface_case.html').read_text()
 page=template.replace('__TITLE__',html.escape(sid+' · '+sel['label'])).replace('__FIG3D__',snippet(fig,'scene3d')).replace('__ANGLE__',snippet(ang,'angles')).replace('__RADIAL__',snippet(radial,'radial')).replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
 (out/'index.html').write_text(page)
 return clean(info)
def index_page(cases,summary):
 blocks=[]
 for f in FOLDS:
  blocks.append('<h2>'+f+'</h2><div class="cases">')
  for c in cases:
   if c['scene']!=f:continue
   key=c['sample_id'].replace('/','__')
   detail='无W5预测：空表面池。保留六视角与W1/W2对照；无有效3D GT。' if c['abstained'] else f'W5 {c["final_error"]:.2f} cm · W2 {c["comparison"]["w2"]["error3d"]:.2f} cm<br>候选 {c["candidate_count"]} · 近GT {c["near_count"]} · 视锥±{c["theta"]:.1f}°'
   blocks.append(f'<a class="case" href="{c["page"]}"><img src="cases/{key}/Cam1.jpg" loading="lazy"><b>{c["label"]}</b><span>{c["sample_id"]}</span><span>{detail}</span></a>')
  blocks.append('</div>')
 table='<table><thead><tr><th>四折等权，共同成功样本</th><th>3D cm ↓</th><th>2D ↓</th><th>角度° ↓</th><th>AP ↑</th></tr></thead><tbody>'
 mm={**summary['baseline_common_macro'],'W5 全局平均':summary['macro']['global_mean'],'W5 argmax':summary['macro']['argmax']}
 for k,m in mm.items():table+=f'<tr><td>{k}</td><td>{m["distance_3d"]:.2f}</td><td>{m["distance_2d_normalized"]:.5f}</td><td>{m["angle_degrees_using_evaluation_gt_eye"]:.2f}</td><td>{m["inout_ap"]:.5f}</td></tr>'
 table+='</tbody></table>'
 return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>W5 表面候选与预测审查</title><style>
 body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f5f7fb;color:#172033;max-width:1500px;margin:auto;padding:24px}a{color:#2357a4}.cases{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.case{background:white;padding:13px;border:1px solid #d9e0ea;border-radius:10px;text-decoration:none;color:inherit;display:grid;gap:5px}.case img{width:100%;aspect-ratio:4/3;object-fit:contain}.case:hover{border-color:#4168ad}.case span{font-size:14px}.notes{padding:18px;background:white;border-radius:9px;margin:16px 0}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px 12px;border-bottom:1px solid #dae2ed}.scroll{overflow:auto}h1{font-size:29px}@media(max-width:900px){.cases{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:560px){.cases{grid-template-columns:1fr}body{padding:12px}}</style>
 <h1>W5 · 表面候选与预测审查</h1><p>4场景各7例诊断＋全部4例拒绝定位 · 冻结四折seed42 · 单位cm · 不训练、不改候选或预测</p>
 <div class="notes"><b>先看三件事：</b>GT附近有没有候选？监督q和预测p分别集中在哪里？全局平均与最高概率点落在哪里？<br>每例含可旋转3D、实际候选方向、距离分布、六视角投影／2D概率热图，以及W1/W2/W5同样本对照。<br>
 W5不再使用25条离散射线取点。点云上下文仅展示抽样，实际候选全部保留；不足1200不补点。GT仅用于诊断。<br>
 选例顺序：最低、中位、最高误差、相对W2改善最多、退步最多、无近GT候选、有覆盖但预测差；每场景依次去重，后面的“最多”指尚未被选中的样本。不是随机样本，不代表发生频率。近GT固定为场景尺度5%，不是5cm。</div>
 <div class="notes"><b>完整结果（不是下方精选案例的平均）：</b><div class="scroll">'''+table+'''</div><p>2150输入，2146成功；4例空表面拒绝，异常失败0。4例均无有效3D GT，因此3D评价仍1770例；2D/AP基线已限相同成功样本。覆盖改善未转化为定位改善，W1仍为当前最佳。</p></div>'''+''.join(blocks)+'''
 <p><a href="selection.json">逐例指标</a> · <a href="README.md">审查说明</a> · <a href="validation.json">核验记录</a> · <a href="../index.html">原S2候选审查</a> · <a href="../progress_report_20261014/index.html">阶段汇报</a></p></html>'''
@torch.inference_mode()
def main():
 torch.set_num_threads(2);cv2.setNumThreads(2);OUT.mkdir(parents=True,exist_ok=True)
 summary=json.loads((SOURCE/'summary.json').read_text());assert summary['status']=='complete'
 hashes=json.loads((SOURCE/'source_hashes.json').read_text());assert all(file_hash(ROOT/k)==v for k,v in hashes.items())
 old_hash=file_hash(ROOT/'outputs/candidate_coverage_review_v1/index.html')
 gt3=readmap(ds.V2/'evaluation_only.jsonl');gt2=ds.train_labels();cases=[];selection=[]
 for f in FOLDS:
  pp=predictions(f);ss=select(f,pp);selection.extend(ss)
  rows={r['sample_id']:r for r in ds.rows_for(f) if r['split']=='test'};audit=readmap(SOURCE/f/'input_audit.jsonl')
  for sel in ss:
   sid=sel['sample_id'];cases.append(create(sel,rows[sid],audit[sid],pp,gt3.get(sid,{}),gt2[sid]))
   print('CASE',len(cases),sid,sel['role'],flush=True);atomic_json(OUT/'progress.json',dict(status='running',rendered=len(cases),expected=32))
 assert len(cases)==32 and sum(c['abstained'] for c in cases)==4 and len({c['sample_id'] for c in cases})==32
 atomic_json(OUT/'selection.json',cases);atomic_json(OUT/'selection_rules.json',dict(no_training=True,per_scene=7,abstentions='all 4',roles=ROLES,ordered_unique=True,selection=selection,GT_usage='offline diagnostics only',probabilities='saved outputs; no re-inference',radius_scene_fraction=.05))
 lib=OUT/'plotly.min.js'
 if not lib.exists():lib.symlink_to(ROOT/'outputs/candidate_coverage_review_v1/plotly.min.js')
 (OUT/'index.html').write_text(index_page(cases,summary))
 (OUT/'README.md').write_text("""# W5结果审查
四场景各7例逐类去重＋全部4例拒绝定位，共32例；不是随机频率样本。
实际候选、预测概率、深度支持mask读取原评价文件；监督/ROI只在已完成结果上离线计算。保存全局平均与概率重算最大差<0.005 cm；argmax与原评价一致。
3D显示全部候选；灰色上下文点云确定性裁剪/抽样最多6000点，不能用来衡量真实建图密度。
W5直接选表面点，没有25条采样射线；角度图显示真实候选方向，距离图为候选数和概率质量。
六视角均去畸变；白圈为独立2D GT，红十字为3D GT重投影。图外/相机后坐标不吸附到图像边缘。
热图用候选概率投影＋展示高斯平滑，每视角色阶独立。画面内概率不重新归一化，图外/相机后概率单列；平滑越界部分会被裁剪。热图未额外按单视角遮挡删除候选，也不是新的热图预测网络。
ROI是s_i>0.2*max(s)的有效候选；ROI内由表面偏好形成q，不是纯GT2D概率。测试GT仅用于展示/诊断。
近GT指场景尺度5%，不是5cm；最近离散候选不是全局平均误差的下界。
2150输入，2146成功；4例空池拒绝、异常失败0。拒绝例均无有效3D目标GT，不伪造W5输出。
""")
 public=ROOT/'outputs/candidate_coverage_review_v1/w5_review'
 if not public.exists():public.symlink_to(OUT,target_is_directory=True)
 assert public.resolve()==OUT.resolve() and file_hash(ROOT/'outputs/candidate_coverage_review_v1/index.html')==old_hash
 assert all(file_hash(ROOT/k)==v for k,v in hashes.items())
 val=dict(status='passed',at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=32,normal_cases=28,abstentions=4,scene_counts={f:sum(c['scene']==f for c in cases) for f in FOLDS},max_saved_mean_replay_difference_cm=max(c['replay_difference'] for c in cases),points_match_frozen=True,points_original_cloud_subset=True,argmax_matches_saved=True,probabilities_normalized=True,invalid_probability_zero=True,old_review_unchanged=True,frozen_sources_unchanged=True,renderer_sha256=file_hash(__file__),template_sha256=file_hash(Path(__file__).with_name('w5_surface_case.html')),W5_summary_sha256=file_hash(SOURCE/'summary.json'))
 atomic_json(OUT/'validation.json',val);atomic_json(OUT/'progress.json',dict(status='complete',rendered=32))
 print('REVIEW_COMPLETE',json.dumps(val,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
