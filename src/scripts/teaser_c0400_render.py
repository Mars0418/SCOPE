from pathlib import Path
import sys,json,math,html,hashlib,zipfile,os
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');sys.path.insert(0,str(R/'src'))
O=R/'outputs/teaser_c0400_cases_v1'
cases=json.loads((O/'cases.json').read_text())
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(n):return ImageFont.truetype(FONT,n)
C={'initial':'#f29b27','final':'#168ff0','head':'#ae56db','gt':'#00c86b','eye':'#ffffff'}
def project(v,xyz):
 xyz=np.asarray(xyz,float).reshape(-1,3);rt=np.asarray(v['RT']);K=np.asarray(v['K']);dist=np.asarray(v['distortion']) if v['distortion'] else None
 z=(xyz@rt[:,:3].T+rt[:,3])[:,2]
 uv=cv2.projectPoints(xyz,cv2.Rodrigues(rt[:,:3])[0],rt[:,3],K,dist)[0][:,0]
 return uv,z
def geometry(e,v):
 E=np.array(e['eye_input_cm']);P=np.array(e['prediction_cm']);T=np.array(e['target_cm']);r=np.linalg.norm(P-E)
 pts=np.stack([E,P,T,E+r*np.array(e['initial_direction']),E+r*np.array(e['auxiliary_direction'])])
 return project(v,pts)
def line(draw,a,b,color,width=6,dash=False,arrow=True):
 a=np.asarray(a,float);b=np.asarray(b,float);delta=b-a;length=np.linalg.norm(delta)
 if not np.isfinite(length) or length<1:return
 if dash:
  for t in np.arange(0,length,25):
   q=a+delta*min(t/length,1);r=a+delta*min((t+15)/length,1);draw.line([tuple(q),tuple(r)],fill=color,width=width)
 else:
  draw.line([tuple(a),tuple(b)],fill='white',width=width+3)
  draw.line([tuple(a),tuple(b)],fill=color,width=width)
 if arrow:
  u=delta/length;n=np.array([-u[1],u[0]]);head=max(17,width*3)
  draw.polygon([tuple(b),tuple(b-u*head+n*head*.45),tuple(b-u*head-n*head*.45)],fill=color)
def star(draw,p,r=17):
 p=np.asarray(p);a=np.arange(10)*np.pi/5-np.pi/2;rs=np.where(np.arange(10)%2==0,r,r*.43)
 q=np.stack([p[0]+np.cos(a)*rs,p[1]+np.sin(a)*rs],axis=1)
 draw.polygon([tuple(x) for x in q],fill=C['gt'],outline='white',width=2)
def overlay(e,v,im,head=False,weights=None):
 out=im.copy().convert('RGB');d=ImageDraw.Draw(out);s=im.width/v['width'];uv,z=geometry(e,v);uv*=s
 if weights is not None:
  arr=np.load(O/'cases'/e['folder']/'model_replay.npz');q,qz=project(v,arr['points_cm']);q*=s
  vi=next(i for i,x in enumerate(e['views']) if x['camera']==v['camera'])
  occ=arr['occlusion_weight'][vi];qv=(qz>0)&(q[:,0]>=0)&(q[:,0]<im.width)&(q[:,1]>=0)&(q[:,1]<im.height)
  w=np.asarray(weights);norm=np.clip(w/max(np.quantile(w,.98),1e-8),0,1)
  layer=Image.new('RGBA',out.size);ld=ImageDraw.Draw(layer)
  for i in np.argsort(w):
   if not qv[i]:continue
   x,y=q[i];col=tuple(int(a*255) for a in plt.cm.turbo(norm[i])[:3]);a=int(60+195*np.clip(occ[i],0,1));radius=3+6*norm[i]
   ld.ellipse((x-radius,y-radius,x+radius,y+radius),fill=(*col,a))
  out=Image.alpha_composite(out.convert('RGBA'),layer).convert('RGB');d=ImageDraw.Draw(out)
 if z[0]>0:
  for ix,c,dash in [(3,C['initial'],True),(4,C['head'],False)] if head else [(3,C['initial'],True)]:
   if z[ix]>0:
    ok,a,b=cv2.clipLine((0,0,out.width,out.height),tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(np.clip(uv[ix],-1e6,1e6)).astype(int)))
    if ok:line(d,a,b,c,width=max(4,round(7*s/.6)),dash=dash)
  if z[1]>0:line(d,uv[0],uv[1],C['final'],width=max(4,round(7*s/.6)))
  x,y=uv[0];d.ellipse((x-7,y-7,x+7,y+7),fill='white',outline='#25334d',width=2)
 if z[1]>0:
  x,y=uv[1];d.ellipse((x-13,y-13,x+13,y+13),outline='white',width=6);d.ellipse((x-12,y-12,x+12,y+12),outline=C['final'],width=4)
 if z[2]>0:star(d,uv[2])
 return out
def cropbox(e,v):
 uv,z=geometry(e,v);w,h=v['width'],v['height'];b=v['head_bbox_xyxy']
 pts=[uv[i] for i in range(5) if z[i]>0 and 0<=uv[i,0]<w and 0<=uv[i,1]<h]+[np.array(b[:2]),np.array(b[2:])]
 p=np.array(pts);lo=p.min(0);hi=p.max(0);pad=max(np.max(hi-lo)*.13,70)
 lo-=pad;hi+=pad;cx,cy=(lo+hi)/2;ww=max(hi[0]-lo[0],(hi[1]-lo[1])*1.35);hh=ww/1.35
 if hh>h:hh=h;ww=min(w,hh*1.35)
 if ww>w:ww=w;hh=min(h,ww/1.35)
 x=max(0,min(w-ww,cx-ww/2));y=max(0,min(h-hh,cy-hh/2))
 return tuple(map(int,[x,y,x+ww,y+hh]))
def crop(im,e,v):
 box=cropbox(e,v);s=im.width/v['width'];box=tuple(round(k*s) for k in box)
 return im.crop(box).resize((1200,889),Image.Resampling.LANCZOS)
def svg(e,v,d,head=False):
 uv,z=geometry(e,v);W,H=v['width'],v['height'];parts=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}"><image href="{v["camera"]}_original.jpg" width="{W}" height="{H}"/>']
 for i,key,dashed in [(3,'initial',True),(4,'head',False),(1,'final',False)]:
  if i==4 and not head:continue
  if z[0]<=0 or z[i]<=0:continue
  a,b=uv[0],uv[i];c=C[key]
  parts.append(f'<defs><marker id="{key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker></defs>')
  dash='stroke-dasharray="30 20"' if dashed else ''
  parts.append(f'<path d="M {a[0]:.3f} {a[1]:.3f} L {b[0]:.3f} {b[1]:.3f}" fill="none" stroke="{c}" stroke-width="10" {dash} marker-end="url(#{key})"/>')
 for i,key,r in [(0,'eye',12),(1,'final',22)]:
  x,y=uv[i];parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{C[key]}" stroke-width="8"/>')
 p=uv[2];a=np.arange(10)*np.pi/5-np.pi/2;rs=np.where(np.arange(10)%2==0,30,13)
 points=' '.join(f'{p[0]+np.cos(t)*r:.3f},{p[1]+np.sin(t)*r:.3f}' for t,r in zip(a,rs))
 parts.append(f'<polygon points="{points}" fill="{C["gt"]}" stroke="white" stroke-width="3"/></svg>')
 (d/(v['camera']+('_with_direction_head.svg' if head else '_overlay.svg'))).write_text(''.join(parts))
def panel(e,imgs,title,head=False):
 w=1200*len(imgs);out=Image.new('RGB',(w,1069),'white');dr=ImageDraw.Draw(out)
 dr.text((22,12),f'{e["case_id"]} | {e["sample_id"]} | {title}',font=font(25),fill='#162239')
 dr.text((22,53),f'3D {e["distance_cm"]:.2f} cm   |   Initial {e["initial_input_deg"]:.2f} deg -> target {e["final_input_deg"]:.2f} deg   |   Head {e["auxiliary_input_angle_deg"]:.2f} deg',font=font(23),fill='#33445c')
 for i,(cam,im) in enumerate(imgs):
  out.paste(im,(i*1200,125));dr.text((i*1200+20,94),cam,font=font(21),fill='#33445c')
 labels=[('initial','Initial direction'),('final','Eye to predicted target'),('gt','GT target')]
 if head:labels.insert(2,('head','Direction head'))
 x=20
 for key,label in labels:
  dr.rectangle((x,1030,x+22,1052),fill=C[key]);dr.text((x+30,1027),label,font=font(18),fill='#25334d');x+=len(label)*11+75
 return out
def cloudplot(e,d,arr):
 if e['dataset']=='MVGT':cloud=np.load(e['row']['cache_path'])['proposal_cloud']
 else:
  depth=np.load(e['row']['depth']);depth=np.squeeze(depth)
  if depth.ndim!=2:return
  # GFIE released float16 depth stores meters; convert to cm.
  H,W=depth.shape;K=np.asarray(e['views'][0]['K']).copy();K[0]*=W/e['views'][0]['width'];K[1]*=H/e['views'][0]['height']
  yy,xx=np.mgrid[0:H:5,0:W:5];zz=depth[::5,::5].astype(float)*100
  cloud=np.stack([(xx-K[0,2])*zz/K[0,0],(yy-K[1,2])*zz/K[1,1],zz],-1).reshape(-1,3);cloud=cloud[(cloud[:,2]>0)&(cloud[:,2]<1500)]
 E=np.array(e['eye_input_cm']);P=np.array(e['prediction_cm']);T=np.array(e['target_cm']);D=np.linalg.norm(T-E)
 cloud=cloud[np.linalg.norm(cloud-(E+T)/2,axis=1)<max(120,D*.9)]
 if len(cloud)>16000:cloud=cloud[np.linspace(0,len(cloud)-1,16000).astype(int)]
 rt=np.asarray(e['views'][0]['RT'])
 def trans(x):
  a=np.asarray(x)@rt[:,:3].T+rt[:,3];return a[..., [0,2,1]]*np.array([1,1,-1])
 q=trans(cloud);pts=trans(arr['points_cm']);eye=trans(E);gt=trans(T);pred=trans(P);pr=arr['probabilities']
 fig=plt.figure(figsize=(10,8),dpi=150);ax=fig.add_subplot(111,projection='3d')
 if len(q):ax.scatter(*q.T,c='#bdc5cc',s=.8,alpha=.22,rasterized=True)
 ax.scatter(*pts.T,c=pr,cmap='turbo',s=12,vmin=0,vmax=max(np.quantile(pr,.98),1e-8),alpha=.9)
 for point,key,style in [(E+D*np.array(e['initial_direction']),'initial','--'),(E+D*np.array(e['auxiliary_direction']),'head','-'),(P,'final','-')]:
  a=trans(point);ax.plot(*np.stack([eye,a]).T,color=C[key],ls=style,lw=2.5,label=key)
 ax.scatter(*gt,c=C['gt'],s=180,marker='*',edgecolor='white',label='GT');ax.scatter(*pred,c=C['final'],s=65,marker='o',edgecolor='white');ax.scatter(*eye,c='black',s=35)
 center=(eye+gt)/2;rad=max(70,D*.65)
 for fn,k in [(ax.set_xlim,0),(ax.set_ylim,1),(ax.set_zlim,2)]:fn(center[k]-rad,center[k]+rad)
 ax.set_box_aspect((1,1,1));ax.view_init(elev=23,azim=-63);ax.set_xlabel('Camera X (cm)');ax.set_ylabel('Camera Z (cm)');ax.set_zlabel('-Camera Y (cm)')
 ax.set_title(f'{e["case_id"]}: original candidates & final probabilities');ax.legend(loc='upper left');fig.tight_layout();fig.savefig(d/'geometry_3d.png');plt.close(fig)
 np.savez_compressed(d/'geometry_3d.npz',cloud_cm=cloud,**{k:arr[k] for k in ['points_cm','probabilities','eye_input_cm','target_cm','prediction_cm','initial_direction','auxiliary_direction']})
CSS='body{font:16px/1.65 system-ui,sans-serif;background:#f3f6fa;color:#17283f;max-width:1500px;margin:auto;padding:30px}h1{font-size:30px}h2{font-size:23px;margin-top:36px}a{color:#126bbc}img{max-width:100%;border-radius:8px}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:9px;border-bottom:1px solid #dce3eb;text-align:left}p{max-width:1200px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}.card{background:white;border:1px solid #dce3eb;padding:16px;border-radius:14px}.note{background:#e4edf8;padding:18px;border-radius:12px}.links{display:flex;gap:18px;flex-wrap:wrap}button{padding:10px 18px;margin-right:8px;cursor:pointer}small{color:#556880}@media(max-width:800px){.grid{grid-template-columns:1fr}body{padding:15px}}'
def page(title,body):return '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+CSS+'</style><body>'+body+'</body></html>'
recs={'M09':'多视角方向头明显改善，优先看','M13':'多视角方向头与目标点共同改善','M14':'多视角方向头与目标点共同改善','M15':'目标点非常准确，同时方向头改善','M12':'目标点精确，方向头改善较小','M08':'目标点精确的厨房备选','M10':'目标点精确，但方向头变差，不用于方向头修正论证','G02':'单视角大幅方向修正','G03':'单视角大幅方向修正','G06':'单视角精确定位备选'}
for n,e in enumerate(cases,1):
 if (O/"cases"/e["folder"]/"index.html").exists():
  prior=json.loads((O/"cases"/e["folder"]/"case.json").read_text());e.update(prior);continue
 d=O/'cases'/e['folder'];arr=np.load(d/'model_replay.npz')
 views=sorted([v for v in e['views'] if v['useful']],key=lambda v: -v['arrow_separation_px'])[:2]
 if not views:views=e['views'][:2]
 e['selected_cameras']=[v['camera'] for v in views];e['recommendation']=recs.get(e['case_id'],'备选')
 imgs=[];heads=[];probimgs=[];attimgs=[[],[]];allimgs=[]
 for v in e['views']:
  im=Image.open(v['image']).convert('RGB');im.thumbnail((2400,1800),Image.Resampling.LANCZOS)
  over=overlay(e,v,im);thumb=over.resize((800,round(over.height*800/over.width)))
  cv=Image.new('RGB',(800,660),'white');cv.paste(thumb,(0,35));ImageDraw.Draw(cv).text((10,5),v['camera']+(' | target visible' if v['useful'] else ' | context view'),font=font(18),fill='#17283f');allimgs.append(cv)
  if v not in views:continue
  cam=v['camera'];p=d/(cam+'_original.jpg')
  if not p.exists():p.symlink_to(v['image'])
  over.save(d/(cam+'_overlay.png'));c=crop(over,e,v);c.save(d/(cam+'_crop.png'));imgs.append((cam,c))
  h=overlay(e,v,im,head=True);h.save(d/(cam+'_with_direction_head.png'));heads.append((cam,crop(h,e,v)))
  for sh in [False,True]:svg(e,v,d,sh)
  prob=overlay(e,v,im,weights=arr['probabilities']);prob.save(d/(cam+'_candidates.png'));probimgs.append((cam,crop(prob,e,v)))
  for t in range(2):
   att=overlay(e,v,im,weights=arr['interaction_attention'][t]);att.save(d/(cam+f'_attention_round{t+1}.png'));attimgs[t].append((cam,crop(att,e,v)))
 plain=panel(e,imgs,'target localization');plain.save(d/'pair.png');plain.resize((min(1600,plain.width),round(plain.height*min(1600,plain.width)/plain.width))).save(d/'preview.jpg',quality=90)
 panel(e,heads,'direction head + target',True).save(d/'pair_with_direction_head.png')
 panel(e,probimgs,'final candidate probabilities').save(d/'candidate_probability.jpg',quality=93)
 for t in range(2):panel(e,attimgs[t],f'attention round {t+1}').save(d/f'attention_round{t+1}.jpg',quality=93)
 contact=Image.new('RGB',(800*min(3,len(allimgs)),660*math.ceil(len(allimgs)/3)),'white')
 for i,im in enumerate(allimgs):contact.paste(im,((i%3)*800,(i//3)*660))
 contact.save(d/'all_views.jpg',quality=90)
 cloudplot(e,d,arr)
 (d/'case.json').write_text(json.dumps(e,ensure_ascii=False,indent=2))
 alt=''.join(f'<tr><td>{html.escape(k)}</td><td>{v.get("distance_3d_cm",0):.2f}</td><td>{v.get("initial_angle_deg",0):.2f}</td><td>{v.get("angle_deg",0):.2f}</td></tr>' for k,v in e['other_predictions'].items())
 body=f'<a href="../../index.html">← 全部案例</a><h1>{e["case_id"]} · {e["sample_id"]}</h1><p>{e["recommendation"]}</p>'
 body+=f'<div class="note">B0 · λ10 · seed42 · best-3D · global_mean。图中角度以实际模型输入眼点 E_input 计算：初始 {e["initial_input_deg"]:.2f}° → 目标点 {e["final_input_deg"]:.2f}°；真实方向头 {e["auxiliary_input_angle_deg"]:.2f}°；3D误差 {e["distance_cm"]:.2f} cm。<br>橙虚线：初始方向；蓝实线/圆：眼点→最终预测点；绿星：同一3D GT投影；紫实线：实际辅助方向头。射线显示长度统一取预测目标距离，并非初始深度预测。</div>'
 body+='<h2>目标定位与多视角投影</h2><a href="pair.png"><img src="pair.png"></a><h2>加入实际方向头输出</h2><a href="pair_with_direction_head.png"><img src="pair_with_direction_head.png"></a>'
 body+='<h2>候选点与最终概率</h2><p>所有点来自原模型候选集；颜色由低到高为蓝→绿→红，透明度使用原软遮挡权重。颜色按各图98分位缩放，不能跨图直接比较绝对概率。无候选坐标移动。</p><img src="candidate_probability.jpg">'
 body+='<h2>两轮真实交互注意力</h2><p>颜色为各轮 attention 的候选权重，不是每轮最终目标概率。注意力图本身不构成因果证明。</p><img src="attention_round1.jpg"><img src="attention_round2.jpg">'
 body+='<h2>3D 几何检查</h2><p>MVGT灰色为Pi3X场景点云；GFIE灰色为原始深度反投影，仅作场景参考。彩色点为实际模型候选。</p><img src="geometry_3d.png"><h2>全部视角</h2><img src="all_views.jpg">'
 body+='<h2>原图与可编辑素材</h2><div class="links">'
 for v in views:
  cam=v['camera']
  for suffix,label in [('_original.jpg','原图'),('_crop.png','裁剪图'),('_overlay.svg','矢量标注'),('_with_direction_head.svg','方向头矢量标注')]:body+=f'<a href="{cam}{suffix}">{cam} {label}</a>'
 body+='</div><p><a href="model_replay.npz">模型输出 NPZ</a> · <a href="geometry_3d.npz">几何 NPZ</a> · <a href="case.json">坐标/指标/来源 JSON</a></p>'
 body+='<h2>其他seed与选模核对</h2><p>下表角度沿用原评估参考眼点 E_ref，不能与上方 E_input 角度直接混算；主图固定用 seed42 best-3D，不按样本换checkpoint。</p><table><tr><th>checkpoint</th><th>3D / cm</th><th>初始 / °</th><th>最终目标 / °</th></tr>'+alt+'</table>'
 body+=f'<p><small>checkpoint: {html.escape(e["checkpoint"])}<br>SHA256: {e["checkpoint_sha256"]}<br>CPU重放坐标偏差 {e["replay_xyz_difference_cm"]:.6f} cm。最近候选距GT {e["nearest_candidate_to_gt_cm"]:.2f} cm；预测点距最近候选 {e["prediction_to_candidate_cm"]:.2f} cm。</small></p>'
 (d/'index.html').write_text(page(e['case_id']+' C0400案例',body))
 print(n,len(cases),e['case_id'],'rendered',flush=True)
(O/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
body='<h1>C0400 · Teaser 真实案例素材</h1><p>26个测试案例：MVGT 20个，GFIE 6个。优先用多视角案例展示一致投影，用单视角案例补充较大的方向修正。</p><div class="note"><b>固定来源：</b>C0400 B0，WSE400，λ10，原GaT+W1，seed42，验证3D选模，global_mean。MVGT为四折留一场景；GFIE为历史4/2/2抽帧协议测试集，非未来全量协议。<br><b>科学口径：</b>这是原始WSE表面候选，不是后来提出的射线–表面交点采样。候选坐标固定；交互更新表示与评分。蓝线是目标点方向，紫线才是实际方向头。全局均值不保证落在表面。此处为事后挑选的成功案例，不能替代整体评估。</div>'
body+='<p><a href="teaser_materials.zip">下载完整素材包 ZIP</a> · <a href="cases.json">全部坐标与指标</a> · <a href="protocol.json">筛选口径</a></p><h2>优先挑选</h2><table><tr><th>案例</th><th>用途</th><th>3D / cm</th><th>初始角度</th><th>最终目标角度</th><th>实际方向头</th></tr>'
for cid in ['M09','M13','M14','M15','M12','M08','G02','G03','G06']:
 e=next(x for x in cases if x['case_id']==cid);body+=f'<tr><td><a href="cases/{e["folder"]}/index.html">{cid}</a></td><td>{e["recommendation"]}</td><td>{e["distance_cm"]:.2f}</td><td>{e["initial_input_deg"]:.2f}°</td><td>{e["final_input_deg"]:.2f}°</td><td>{e["auxiliary_input_angle_deg"]:.2f}°</td></tr>'
body+='</table><p><small>上表均使用实际输入眼点 E_input。MVGT的三角化参考眼点指标另保存在每个案例页面。三维坐标单位为cm。</small></p><h2>全部案例</h2><p><button onclick="f(\'all\')">全部</button><button onclick="f(\'MVGT\')">MVGT 多视角</button><button onclick="f(\'GFIE\')">GFIE 单视角</button><button onclick="f(\'head\')">方向头改善 ≥ 5°</button></p><div class="grid">'
for e in cases:
 gain=e['initial_input_deg']-e['auxiliary_input_angle_deg'];url='cases/'+e['folder']+'/index.html'
 body+=f'<article class="card" data-d="{e["dataset"]}" data-h="{gain}"><a href="{url}"><img loading="lazy" src="cases/{e["folder"]}/preview.jpg"><h3>{e["case_id"]} · {e["sample_id"]}</h3></a><p>{e["recommendation"]}<br>3D {e["distance_cm"]:.2f} cm · 初始 {e["initial_input_deg"]:.2f}° → 目标 {e["final_input_deg"]:.2f}°<br>实际方向头 {e["auxiliary_input_angle_deg"]:.2f}° · 改善 {gain:+.2f}°</p></article>'
body+='</div><script>function f(x){document.querySelectorAll(".card").forEach(e=>e.hidden=!(x==="all"||e.dataset.d===x||x==="head"&&Number(e.dataset.h)>=5))}</script>'
(O/'index.html').write_text(page('C0400 Teaser案例素材',body))
files=[p for p in O.rglob('*') if p.is_file() and p.name not in ['teaser_materials.zip','export_manifest.json','http.log','http.pid'] and p.suffix not in ['.log']]
manifest=[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
(O/'export_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(O/'teaser_materials.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for p in files+[O/'export_manifest.json']:z.write(p,p.relative_to(O))
with zipfile.ZipFile(O/'teaser_materials.zip') as z:assert z.testzip() is None
print('DONE',len(files),'files',round((O/'teaser_materials.zip').stat().st_size/1024**2,1),'MiB',flush=True)

