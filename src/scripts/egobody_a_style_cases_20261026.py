"""A0-A2 style probability visualization for four frozen EgoBody interim test splits."""
from pathlib import Path
import os,sys,json,hashlib,datetime,importlib.util,argparse,math,html
import numpy as np
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'outputs/egobody_gaze400_noh52_v1'
COLORS={'GT':'#ffd43b','eye':'#ffffff','current':'#00e4ff','previous':'#f472d0','argmax':'#ff6868','GaT':'#7cff86','headbox':'#31e98a'}
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def extraction(root):
 import torch
 root=Path(root);m=read(root/'selection.json');test=Path(m['new_test_root']);tm=read(test/'manifest.json')
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 torch.set_num_threads(2)
 save(root/'inference_allocation.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),physical_gpu_idx=os.environ.get('SLURM_JOB_GPUS'),started_utc=now()))
 a=module(R/'src/scripts/egobody_drop_h52_20261025.py','case_adapter');inp,run,_=a.configure()
 records=[]
 for key in tm['keys']:
  meta=tm['runs'][key];ckpath=test/key/'best_3d_snapshot.pt';assert sha(ckpath)==meta['checkpoint_sha256']
  ck=torch.load(ckpath,map_location='cpu',weights_only=True)
  model,_,_=run.build_model('C0400',meta['seed']);model.load_state_dict(ck['state_dict']);model=model.cuda().eval()
  for c in [c for c in m['cases'] if c['key']==key]:
   dest=root/c['case_id'];dest.mkdir(exist_ok=True)
   ds=inp.Dataset([c['row']],meta['fold']);assert ds.usable_indices().tolist()==[0]
   with torch.inference_mode():
    x,y,_=ds.batch([0],'cuda');pred=model(x)
   xyz=pred['gaze_xyz_m'][0].cpu().numpy().astype(np.float64)
   expected=np.array(c['new_prediction']['gaze_xyz_master_m'])
   assert np.max(np.abs(xyz-expected))<1e-4,(key,c['sample_id'],xyz,expected)
   vals={k:x[k][0].cpu().numpy() for k in ['K','RT','image_hw','eye_xyz','scene_scale_m','query_xyz_m','query_mask','direction_world','head_uv','head_point_valid','head_valid']}
   vals.update(probabilities=pred['probabilities'][0].cpu().numpy(),inout_probability=pred['inout_probability'][0].cpu().numpy(),
    auxiliary_direction=pred['auxiliary_direction'][0].cpu().numpy(),projection_valid=pred['valid'][0].cpu().numpy(),
    point_visibility=pred['point_visibility'][0].cpu().numpy())
   with np.load(inp.raw_dir(c['row'])/'geometry.npz',allow_pickle=False) as z:
    cloud=z['proposal_cloud'];vals['view_present']=z['view_present']
   vals['context_cloud']=cloud[np.linspace(0,len(cloud)-1,min(4000,len(cloud))).astype(int)]
   p=vals['probabilities'];support=vals['projection_valid'].any(0)
   assert np.isfinite(p).all() and np.all(p>=0) and abs(float(p.sum())-1)<1e-5
   assert not (p[~support]>1e-9).any()
   np.testing.assert_allclose((p[:,None]*vals['query_xyz_m']).sum(0),xyz,atol=1e-5,rtol=1e-5)
   target=np.array(c['new_prediction']['target_xyz_master_m'])
   nearest=float(100*np.linalg.norm(vals['query_xyz_m'][support]-target,axis=-1).min())
   peak=int(p.argmax());probpath=dest/'probabilities.npz';np.savez_compressed(probpath,**vals)
   detail=dict(case_id=c['case_id'],sample_id=c['sample_id'],checkpoint_sha256=meta['checkpoint_sha256'],protocol_sha256=m['protocol_sha256'],
    probability_sha256=sha(probpath),prediction_max_abs_difference_m=float(np.max(np.abs(xyz-expected))),
    probability_sum=float(p.sum()),supported_candidates=int(support.sum()),candidate_budget=len(p),nearest_supported_candidate_gt_cm=nearest,
    argmax_xyz_m=vals['query_xyz_m'][peak].tolist(),peak_probability=float(p[peak]),scene_scale_m=float(vals['scene_scale_m']),real_views=int(vals['view_present'].sum()),
    same_probabilities_for_2D_3D=True,GT_used_to_construct_heatmap=False,source_sha256=sha(__file__))
   save(dest/'inference_audit.json',detail);records.append(detail)
   print('EXTRACTED',c['case_id'],round(detail['prediction_max_abs_difference_m'],9),flush=True)
  del model;torch.cuda.empty_cache()
 save(root/'inference_complete.json',dict(status='complete',cases=len(records),records=records,completed_utc=now(),source_sha256=sha(__file__)))
def project(point,K,RT,size=448):
 cam=np.asarray(RT)[:,:3]@np.asarray(point)+np.asarray(RT)[:,3]
 pix=np.asarray(K)@cam
 if cam[2]<=0:return None,'behind'
 uv=pix[:2]/pix[2]
 if not np.isfinite(uv).all():return None,'invalid'
 return uv,('in' if (uv>=0).all() and (uv<size).all() else 'out')
STYLE="""
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#101923;color:#e4edf7;font:16px/1.65 system-ui,-apple-system,sans-serif}
main{max-width:1500px;margin:auto;padding:28px}h1{font-size:30px;line-height:1.3;margin:12px 0}h2{font-size:23px;margin-top:30px}h3{margin:5px 0}
p{overflow-wrap:anywhere}.sub{color:#aabacc;font-size:14px}a{color:#8bd4ff}img{max-width:100%;height:auto;display:block}
nav,.controls,.legend{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0;align-items:center}
nav a,button{border:1px solid #41536a;background:#1a2939;color:#e4edf7;padding:8px 15px;border-radius:8px;text-decoration:none;cursor:pointer;font:inherit}
section,.panel{border:1px solid #304155;border-radius:12px;padding:18px;margin:20px 0;background:#142130}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:16px}.card{border:1px solid #304155;border-radius:10px;overflow:hidden;background:#162638}
.card .body{padding:14px}.card img{width:100%;aspect-ratio:1.48;object-fit:contain;background:#0b1420}
.badge{display:inline-block;background:#263c51;border-radius:5px;padding:2px 8px;font-size:13px}.metrics{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}
.metric{min-width:180px;background:#1b2f43;border-radius:9px;padding:12px 16px}.metric strong{display:block;font-size:23px}.good{color:#89e6ba}.bad{color:#ff9c9c}
canvas{width:100%;height:560px;display:block;touch-action:none;background:#09131f;border-radius:9px}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #34465b;text-align:left}
.table{overflow:auto}.viewgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}details{margin:20px 0}
footer{margin-top:30px;color:#9fb1c5;font-size:13px}.legend span{white-space:nowrap}button:focus,a:focus{outline:2px solid #8bd4ff}
@media(max-width:700px){main{padding:14px}h1{font-size:24px}section,.panel{padding:12px}.metric{min-width:135px}canvas{height:420px}}
"""
CLOUD_JS=r"""
const data=CASE_DATA,cv=document.getElementById('cloud'),ctx=cv.getContext('2d');
let yaw=-.9,pitch=.4,zoom=1,drag=null,pan=[0,0];
const all=[...data.context,...data.points.map(p=>p.slice(0,3)),...data.markers.map(p=>p.xyz)];
const low=[0,1,2].map(i=>Math.min(...all.map(p=>p[i]))),high=[0,1,2].map(i=>Math.max(...all.map(p=>p[i])));
const baseCentre=low.map((v,i)=>(v+high[i])/2),baseSpan=Math.max(...high.map((v,i)=>v-low[i]),1e-6),maxP=Math.max(...data.points.map(p=>p[3]),1e-9);
let centre=baseCentre.slice(),span=baseSpan;
function enabled(id){return !!document.getElementById(id)?.checked}
function transform(p){const x=(p[0]-centre[0])/span,y=(p[1]-centre[1])/span,z=(p[2]-centre[2])/span;
 const a=Math.cos(yaw)*x-Math.sin(yaw)*y,b=Math.sin(yaw)*x+Math.cos(yaw)*y;
 return [a,Math.cos(pitch)*b-Math.sin(pitch)*z,Math.sin(pitch)*b+Math.cos(pitch)*z]}
function screen(p){const t=transform(p),s=Math.min(cv.width,cv.height)*.9*zoom;return [cv.width/2+(t[0]*s+pan[0]*devicePixelRatio),cv.height/2-t[1]*s+pan[1]*devicePixelRatio,t[2]]}
function line(a,b,color,dash=[]){a=screen(a);b=screen(b);ctx.strokeStyle=color;ctx.lineWidth=1.5*devicePixelRatio;ctx.setLineDash(dash.map(x=>x*devicePixelRatio));ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();ctx.setLineDash([])}
function draw(){
 cv.width=Math.round(cv.clientWidth*devicePixelRatio);cv.height=Math.round(cv.clientHeight*devicePixelRatio);ctx.clearRect(0,0,cv.width,cv.height);ctx.font=(13*devicePixelRatio)+'px system-ui';
 if(enabled('rawcontext')){ctx.fillStyle='rgba(130,180,205,.3)';for(const p of data.unfiltered_context.map(p=>screen(p))){ctx.beginPath();ctx.arc(p[0],p[1],devicePixelRatio,0,2*Math.PI);ctx.fill()}}
 if(enabled('context')){ctx.fillStyle='rgba(180,190,200,.22)';for(const p of data.context.map(p=>screen(p)).sort((a,b)=>a[2]-b[2])){ctx.beginPath();ctx.arc(p[0],p[1],devicePixelRatio,0,2*Math.PI);ctx.fill()}}
 if(enabled('candidates'))for(const d of data.points.map(p=>({s:screen(p),p:p[3]})).sort((a,b)=>a.s[2]-b.s[2])){const t=Math.sqrt(d.p/maxP);ctx.fillStyle='rgba('+Math.round(255*t)+','+Math.round(90+150*t)+','+Math.round(255*(1-t))+','+(.22+.78*t)+')';ctx.beginPath();ctx.arc(d.s[0],d.s[1],(1.5+4*t)*devicePixelRatio,0,2*Math.PI);ctx.fill()}
 const markers=data.markers.filter(m=>!m.toggle||enabled(m.toggle));
 if(enabled('rays'))for(const m of markers)if(m.name!=='Eye'&&m.name!=='Argmax')line(data.eye,m.xyz,m.color,[5,4]);
 if(enabled('gat'))line(data.eye,data.gat_end,'#7cff86',[3,5]);
 for(const m of markers){const p=screen(m.xyz);ctx.strokeStyle=m.color;ctx.fillStyle=m.color;ctx.lineWidth=2.5*devicePixelRatio;ctx.beginPath();ctx.arc(p[0],p[1],7*devicePixelRatio,0,2*Math.PI);ctx.stroke();ctx.fillText(m.name,p[0]+10*devicePixelRatio,p[1]-10*devicePixelRatio)}
 if(enabled('gat')){const p=screen(data.gat_end);ctx.fillStyle='#7cff86';ctx.fillText('GaT initial ray',p[0]+8*devicePixelRatio,p[1])}
 for(let i=0;i<3;i++){const end=centre.slice();end[i]+=span*.2;line(centre,end,'#6b7f96');const p=screen(end);ctx.fillStyle='#cbd5e1';ctx.fillText(['X (m)','Y (m)','Z (m)'][i],p[0],p[1])}
}
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,e.shiftKey];cv.setPointerCapture(e.pointerId)});
cv.addEventListener('pointermove',e=>{if(!drag)return;let dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(drag[2]){pan[0]+=dx;pan[1]+=dy}else{yaw+=dx*.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.008))}drag=[e.clientX,e.clientY,drag[2]];draw()});
cv.addEventListener('pointerup',()=>drag=null);cv.addEventListener('pointercancel',()=>drag=null);
cv.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.3,Math.min(8,zoom*Math.exp(-e.deltaY*.001)));draw()},{passive:false});
document.querySelectorAll('.cloud-toggle').forEach(x=>x.onchange=draw);
document.getElementById('reset3d').onclick=()=>{yaw=-.9;pitch=.4;zoom=1;pan=[0,0];centre=baseCentre.slice();span=baseSpan;draw()};
document.getElementById('zoomIn').onclick=()=>{zoom=Math.min(8,zoom*1.3);draw()};
document.getElementById('zoomOut').onclick=()=>{zoom=Math.max(.3,zoom/1.3);draw()};
document.getElementById('focusCandidates').onclick=()=>{const pp=data.points.map(p=>p.slice(0,3)),lo=[0,1,2].map(i=>Math.min(...pp.map(p=>p[i]))),hi=[0,1,2].map(i=>Math.max(...pp.map(p=>p[i])));centre=lo.map((v,i)=>(v+hi[i])/2);span=Math.max(...hi.map((v,i)=>v-lo[i]),.05);zoom=1.5;pan=[0,0];draw()};
new ResizeObserver(draw).observe(cv);draw();
"""
def render(root):
 root=Path(root);m=read(root/'selection.json');assert read(root/'inference_complete.json')['status']=='complete'
 os.environ.setdefault('MPLCONFIGDIR',str(root/'matplotlib_cache'))
 import cv2
 cv2.setNumThreads(1)
 from PIL import Image,ImageDraw,ImageFont
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib import colormaps
 from cvgte.uniform_decode import projected_heatmap
 from experiments.egobody_gaze400_v1.prepare import gt_source
 reader=gt_source().ArchiveReader()
 cameras=read(R/'outputs/egobody_gaze400_v1/cameras.json')
 fpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 font=lambda n:ImageFont.truetype(fpath,n)
 save(root/'render_allocation.json',dict(job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),gpu_requested=0,started_utc=now()))
 cards=[];audit=[]
 for ci,c in enumerate(m['cases']):
  dest=root/c['case_id'];info=read(dest/'inference_audit.json')
  assert sha(dest/'probabilities.npz')==info['probability_sha256']
  with np.load(dest/'probabilities.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
  row=c['row'];npred=c['new_prediction'];opred=c['old_prediction']
  diagnosis=read(dest/'eye_head_diagnosis.json')
  geomdiag=read(dest/'geometry_diagnosis.json') if (dest/'geometry_diagnosis.json').exists() else None
  points=a['query_xyz_m'];p=a['probabilities'];gt=np.asarray(npred['target_xyz_master_m']);eye=np.asarray(npred['annotated_eye_xyz_master_m'])
  current=np.asarray(npred['gaze_xyz_master_m']);previous=np.asarray(opred['gaze_xyz_master_m']);peak=points[int(p.argmax())]
  names=['master','sub_1','sub_2','sub_3','sub_4'];views=[];panels=[];eye_panels=[]
  for v in np.flatnonzero(a['view_present']):
   cam=names[v];entry=row['rgb_entries'][cam];raw=cv2.imdecode(np.frombuffer(reader.read('kinect_color.zip',entry),np.uint8),cv2.IMREAD_COLOR)
   assert raw is not None
   raw=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB);hh,ww=raw.shape[:2]
   K=np.array(cameras[row['recording']][cam]['K']);K[0]*=448/ww;K[1]*=448/hh
   np.testing.assert_allclose(K,a['K'][v],rtol=1e-5,atol=1e-4)
   bg=cv2.resize(raw,(448,448),interpolation=cv2.INTER_AREA)
   bg=cv2.undistort(bg,a['K'][v],np.asarray(cameras[row['recording']][cam]['distortion']))
   Image.fromarray(bg).save(dest/(cam+'_rgb.jpg'),quality=94)
   heat,meta=projected_heatmap(points,p,a['K'][v],a['RT'][v],size=448,sigma_pixels=4.)
   assert abs(float(heat.sum())-meta['in_frame_mass'])<1e-6
   norm=heat/max(float(heat.max()),1e-30)
   color=colormaps['inferno'](norm)[...,:3]*255;alpha=(.55*(norm>.002))[...,None]
   overlay=Image.fromarray(np.clip(bg*(1-alpha)+color*alpha,0,255).astype(np.uint8))
   dr=ImageDraw.Draw(overlay);details={}
   dv=next(x for x in diagnosis['views'] if x['slot']==int(v))
   headbox=dv['training_head_box_448']
   if headbox is not None:dr.rectangle(headbox,outline=COLORS['headbox'],width=2)
   if diagnosis['eye_headset_head_distance_cm']>10:
    dc=Image.fromarray(bg.copy());dd=ImageDraw.Draw(dc)
    if headbox is not None:dd.rectangle(headbox,outline=COLORS['headbox'],width=2)
    x,y=dv['points']['eye']['pixel'];dd.line((x-9,y,x+9,y),fill='white',width=3);dd.line((x,y-9,x,y+9),fill='white',width=3)
    x,y=dv['points']['headset_head']['pixel'];dd.polygon([(x,y-7),(x+7,y),(x,y+7),(x-7,y)],fill='#ff9b32',outline='black')
    ep=Image.new('RGB',(448,480),'#142130');ep.paste(dc,(0,32));ImageDraw.Draw(ep).text((8,5),cam+' | eye white + / device head orange',font=font(14),fill='white');eye_panels.append(ep)


   for label,xyz,shape in [('GT',gt,'star'),('argmax',peak,'cross'),('current',current,'circle'),('eye',eye,'plus')]:
    uv,state=project(xyz,a['K'][v],a['RT'][v]);details[label]=dict(state=state,pixel=None if uv is None else uv.tolist())
    if state!='in':continue
    x,y=map(float,uv);col=COLORS[label]
    if shape=='circle':dr.ellipse((x-8,y-8,x+8,y+8),outline=col,width=3)
    elif shape=='square':dr.rectangle((x-11,y-11,x+11,y+11),outline=col,width=3)
    elif shape=='star':
     vs=[(x+math.cos(-math.pi/2+j*math.pi/5)*(11 if j%2==0 else 4.5),y+math.sin(-math.pi/2+j*math.pi/5)*(11 if j%2==0 else 4.5)) for j in range(10)]
     dr.polygon(vs,fill=col,outline='#111827')
    elif shape=='cross':
     dr.line((x-6,y-6,x+6,y+6),fill=col,width=2);dr.line((x-6,y+6,x+6,y-6),fill=col,width=2)
    else:
     dr.line((x-8,y,x+8,y),fill=col,width=3);dr.line((x,y-8,x,y+8),fill=col,width=3)
   panel=Image.new('RGB',(448,515),'#142130');pd=ImageDraw.Draw(panel)
   pd.text((9,5),cam,font=font(18),fill='white')
   pd.text((9,29),f"Frame mass {meta['in_frame_mass']:.3f} | in/out P {float(a['inout_probability'][v]):.3f}",font=font(13),fill='#b7c8d9')
   panel.paste(overlay,(0,54))
   outnames=[k+':'+x['state'] for k,x in details.items() if x['state']!='in']
   pd.text((6,502),', '.join(outnames) if outnames else 'All markers in frame',font=font(10),fill='#eab7aa' if outnames else '#a7c7bc')
   panel.save(dest/(cam+'_heatmap.png'));panels.append(panel)
   views.append(dict(camera=cam,slot=int(v),**meta,learned_output_inout_probability=float(a['inout_probability'][v]),markers=details,
     training_head_bbox_448=headbox,head_box_source=diagnosis['head_box_source'],rgb_member=entry[-1],image=f'{cam}_heatmap.png',rgb=f'{cam}_rgb.jpg'))
  columns=min(3,len(panels));nrows=math.ceil(len(panels)/columns)
  collage=Image.new('RGB',(448*columns,76+515*nrows),'#101923');cd=ImageDraw.Draw(collage)
  cd.text((12,8),f"{c['key']} | {c['role']} | 3D {npred['distance_3d_cm']:.2f} cm | angle {npred['angular_error_degrees']:.2f} deg",font=font(17),fill='white')
  cd.text((12,34),c['sample_id'],font=font(13),fill='#b5c7da')
  cd.text((12,55),'GT yellow | prediction cyan | argmax red | eye white | training head crop green',font=font(12),fill='#b5c7da')
  for j,panel in enumerate(panels):collage.paste(panel,(j%columns*448,76+j//columns*515))
  collage.save(dest/'multiview.png');thumb=collage.copy();thumb.thumbnail((850,650));thumb.save(dest/'thumbnail.jpg',quality=88)
  if eye_panels:
   ew=min(3,len(eye_panels));ei=Image.new('RGB',(448*ew,480*math.ceil(len(eye_panels)/ew)),'#142130')
   for ej,ep in enumerate(eye_panels):ei.paste(ep,(ej%ew*448,ej//ew*480))
   ei.save(dest/'eye_tracking_check.png')
  support=a['projection_valid'].any(0);qp=points[support];pp=p[support];scale=float(a['scene_scale_m'])
  # Identical A-series 3D Gaussian display: sigma=.02S, slice through maximum candidate.
  sigma=.02*scale;fig,axes=plt.subplots(1,3,figsize=(15,4.6))
  for ax,(u,v,w) in zip(axes,[(0,1,2),(0,2,1),(1,2,0)]):
   lo=qp[:,[u,v]].min(0)-3*sigma;hi=qp[:,[u,v]].max(0)+3*sigma
   xx,yy=np.meshgrid(np.linspace(lo[0],hi[0],100),np.linspace(lo[1],hi[1],100));density=np.zeros_like(xx)
   for start in range(0,len(qp),64):
    q=qp[start:start+64];pr=pp[start:start+64]
    dd=(xx[...,None]-q[:,u])**2+(yy[...,None]-q[:,v])**2+(peak[w]-q[:,w])**2
    density+=(np.exp(-dd/(2*sigma*sigma))*pr).sum(-1)
   im=ax.imshow(density,extent=[lo[0],hi[0],lo[1],hi[1]],origin='lower',cmap='inferno',aspect='equal')
   ax.set_xlabel('XYZ'[u]+' (m)');ax.set_ylabel('XYZ'[v]+' (m)')
   ax.set_title('XYZ'[w]+f'={peak[w]:.2f} m; sigma={sigma:.3f} m')
   fig.colorbar(im,ax=ax,label='Relative probability density',fraction=.045,pad=.04)
  fig.tight_layout();fig.savefig(dest/'slices.png',dpi=140);fig.savefig(dest/'slices.svg');plt.close(fig)
  markers=[dict(name='Eye',xyz=eye.tolist(),color=COLORS['eye']),dict(name='GT',xyz=gt.tolist(),color=COLORS['GT'],toggle='gt'),
   dict(name='Current',xyz=current.tolist(),color=COLORS['current']),
   dict(name='Argmax',xyz=peak.tolist(),color=COLORS['argmax'],toggle='peak')]
  data=dict(points=np.c_[qp,pp].tolist(),context=a['context_cloud'].tolist(),markers=markers,eye=eye.tolist(),
   gat_end=(eye+a['direction_world']*scale).tolist())
  if (dest/'dense_pi3x_depth_diagnostic.npz').exists():
   with np.load(dest/'dense_pi3x_depth_diagnostic.npz') as z:data['unfiltered_context']=z['points'].tolist()
  save(dest/'scene.json',data)
  delta=c['delta_3d_cm'];changeclass='good' if delta<0 else 'bad'
  before=(m['cases'][ci-1]['case_id']+'/index.html') if ci else None
  after=(m['cases'][ci+1]['case_id']+'/index.html') if ci+1<len(m['cases']) else None
  nav="<nav><a href='../index.html#"+c['key']+"'>返回四组总览</a>"
  if before:nav+="<a href='../"+before+"'>上一个案例</a>"
  if after:nav+="<a href='../"+after+"'>下一个案例</a>"
  nav+='</nav>'
  body=nav+"<h1>"+html.escape(c['key'])+" · "+c['role_zh']+"</h1>"
  body+="<p class='sub'>"+html.escape(c['sample_id'])+"<br>实际房间："+html.escape(row['room'])+" · "+str(len(views))+" 个真实外部视角 · 当前权重第 "+str(c['new_checkpoint_epoch'])+" 轮</p>"
  body+="<div class='metrics'><div class='metric'>本次 3D 误差<strong>"+f"{npred['distance_3d_cm']:.2f} cm"+"</strong></div><div class='metric'>本次角度误差<strong>"+f"{npred['angular_error_degrees']:.2f}°"+"</strong></div><div class='metric'>较上次 3D 变化<strong class='"+changeclass+"'>"+f"{delta:+.2f} cm"+"</strong></div></div>"
  body+="<p>上次（第 "+str(c['old_checkpoint_epoch'])+f" 轮）：{opred['distance_3d_cm']:.2f} cm / {opred['angular_error_degrees']:.2f}°。本例按当前 3D 误差排第 {c['error_rank']} / {c['valid_samples']}；选取类别："+c['role_zh']+"。</p>"
  body+="<div class='legend'>"+''.join("<span style='color:"+COLORS[k]+"'>"+v+"</span>" for k,v in [('GT','★ GT'),('eye','＋ 设备记录眼点'),('headbox','▭ 训练头框'),('current','○ 本次预测'),('argmax','× 最高概率候选')])+"</div>"
  if diagnosis['eye_headset_head_distance_cm']>10:
   stale=diagnosis['temporal_staleness']
   body+="<div class='panel bad'><strong>原始眼动记录停滞：</strong>"+f"眼点与当时设备头部位置相差 {diagnosis['eye_headset_head_distance_cm']:.1f} cm，眼点已 {stale['since_origin_change_ms']:.0f} ms 未更新，但 gaze valid 仍为 1。绿色训练框随记录眼点偏移。"+"<details><summary>查看原始眼点与当时头部位置对照</summary><p>白色十字：记录眼点；橙色菱形：同一条记录中的设备头部位置；绿色框：训练实际裁剪。橙色点仅用于诊断，并非新 GT。</p><a href='eye_tracking_check.png' target='_blank'><img src='eye_tracking_check.png' alt='原始眼点停滞与当前设备头部位置的对照'></a></details></div>"
  body+="<section><h2>多视角 2D 概率热图</h2><p class='sub'>热图来自本次模型的候选概率；GT 仅作标记。绿色框是训练实际使用的眼点投影裁剪框，并非数据集头框标注；白色十字来自 HoloLens 记录眼点。图像显示于 448×448 去畸变标定坐标。点击图片查看大图。</p><a href='multiview.png' target='_blank'><img src='multiview.png' alt='多视角候选概率热图与预测点'></a>"
  body+="<details><summary>逐视角放大及原图</summary><div class='viewgrid'>"
  for v in views:body+="<div><h3>"+v['camera']+"</h3><a href='"+v['image']+"' target='_blank'><img loading='lazy' src='"+v['image']+"?v=headbox2'></a><a href='"+v['rgb']+"' target='_blank'>去畸变 RGB 原图</a></div>"
  body+="</div></details></section>"
  body+="<section><h2>可旋转 3D 候选概率云</h2><p class='sub'>拖动旋转，滚轮缩放，Shift＋拖动平移。亮色、大点代表较高候选概率；灰点是跨视角过滤后、用于候选采样的 Pi3X 点云。坐标单位：米。</p><div class='controls'><button id='reset3d'>重置视角</button><button id='focusCandidates'>聚焦候选区域</button><button id='zoomIn'>放大</button><button id='zoomOut'>缩小</button>"
  for ident,label,checked in [('context','过滤后点云',True),('candidates','候选点',True),('gt','GT',True),('peak','最高概率候选',False),('rays','眼点连线',True),('gat','GaT 初始方向',False)]:
   body+="<label><input class='cloud-toggle' type='checkbox' id='"+ident+"'"+(' checked' if checked else '')+"> "+label+"</label>"
  if 'unfiltered_context' in data:body+="<label><input class='cloud-toggle' type='checkbox' id='rawcontext'> Pi3X 深度反投影（诊断背景）</label>"
  body+="</div><canvas id='cloud' aria-label='可旋转的三维候选概率云'></canvas><p class='sub'>"+f"有效候选 {info['supported_candidates']} / 400；最近候选距 GT {info['nearest_supported_candidate_gt_cm']:.2f} cm；最高候选概率 {info['peak_probability']:.3f}。"+"GaT 线段仅表示初始方向，展示长度取场景尺度，不表示预测距离。</p></section>"
  body+="<p class='sub'>建图有效点 "+str(diagnosis['raw_valid_pi3x_points'])+" → 跨视角一致性过滤后 "+str(diagnosis['post_consistency_points'])+" → 体素合并后 "+str(diagnosis['cached_proposal_points'])+"。"
  if diagnosis['cached_proposal_points']<400:body+="本例候选来源严重稀疏，非浏览器漏载。可使用“聚焦候选区域”检查；可切换缓存 Pi3X 深度反投影背景；该背景只作诊断，不是训练候选来源。"
  body+="</p><details><summary>眼点和头框来源核验</summary><p>眼点来源：官方 HoloLens gaze origin，经 holo_to_kinect12 转入主 Kinect 彩色相机坐标。头框以眼点为中心按 30×30 cm 投影生成，眼点位于框高的 40% 处；这里显示缓存中的实际训练框。眼点投影再三角化属于自洽检查，不能验证它与画面中真实头部对齐。</p><p>"+f"gaze 与 RGB 时间差 {diagnosis['gaze_rgb_dt_ms']:.3f} ms；眼点与设备头部位置相距 {diagnosis['eye_headset_head_distance_cm']:.2f} cm；与 PV 相机中心相距 {diagnosis['eye_pv_camera_distance_cm']:.2f} cm。"+"原始记录眼点未作人工校正。</p><a href='eye_head_diagnosis.json'>眼点、头框与投影审计数据</a>"
  if geomdiag:body+=" · <a href='geometry_diagnosis.json'>过滤前后建图诊断</a>"
  body+="</details>"
  body+="<section><h2>3D 概率场切片</h2><p class='sub'>与 2D 热图使用同一份候选概率；高斯展示宽度为场景尺度的 2%，三个切面穿过最高概率候选点。平滑仅用于显示，颜色强度不是校准置信度。</p><a href='slices.svg' target='_blank'><img loading='lazy' src='slices.png' alt='三维候选概率的三个平面切片'></a></section>"
  body+="<details><summary>各视角投影与概率信息</summary><div class='table'><table><tr><th>视角</th><th>图内概率质量</th><th>模型 in/out 概率</th><th>GT</th><th>本次预测</th></tr>"
  for v in views:body+="<tr><td>"+v['camera']+"</td><td>"+f"{v['in_frame_mass']:.3f}"+"</td><td>"+f"{v['learned_output_inout_probability']:.3f}"+"</td>"+''.join("<td>"+{'in':'图内','out':'图外','behind':'相机后方','invalid':'无效'}[v['markers'][k]['state']]+"</td>" for k in ['GT','current'])+"</tr>"
  body+="</table></div><p class='sub'>in/out 指几何图像范围，不能等同于人体遮挡可见性。</p></details>"
  body+="<footer>已知眼点条件；仅外部视角。案例按误差规则选取，用于诊断，不能代表总体分布。<br><a href='case_metadata.json'>案例数据与核验</a> · <a href='scene.json'>3D 数据</a> · <a href='../selection.json'>完整选例规则</a></footer>"
  body=body.replace("src='multiview.png'","src='multiview.png?v=headbox2'").replace("loading='lazy' src='","loading='lazy' src='")
  page="<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>"+html.escape(c['key']+' · '+c['role_zh'])+"</title><style>"+STYLE+"</style></head><body><main>"+body+"</main><script>"+CLOUD_JS.replace('CASE_DATA',json.dumps(data,allow_nan=False))+"</script></body></html>"
  (dest/'index.html').write_text(page)
  metadata=dict(c,inference=info,views=views,eye_head_diagnosis=diagnosis,geometry_diagnosis=geomdiag,display=dict(reference='A0-A2',sigma_2d_pixels=4,sigma_3d_scale_fraction=.02,GT_used_for_heatmap=False,only_real_exocentric_views=True,training_head_crops_shown=True,previous_prediction_markers_shown=False))
  save(dest/'case_metadata.json',metadata)
  cards.append(dict(case_id=c['case_id'],key=c['key'],role=c['role'],role_zh=c['role_zh'],sample_id=c['sample_id'],room=row['room'],error_cm=npred['distance_3d_cm'],angle_deg=npred['angular_error_degrees'],delta_3d_cm=delta))
  audit.append(dict(case_id=c['case_id'],real_views=len(views),heatmap_mass_verified=True,probability_sha256=info['probability_sha256']))
  save(root/'render_progress.json',dict(done=ci+1,total=len(m['cases']),updated_utc=now()))
  print('RENDERED',ci+1,len(m['cases']),c['case_id'],flush=True)
 reader.close()
 summary=read(Path(m['new_test_root'])/'comparison_to_previous.json')
 body="<h1>EgoBody · 四组 test 典型案例</h1><p>沿用早期 A0–A2 的多视角概率热图、可旋转 3D 候选云与概率切片。每组展示五类案例及训练实际头框；仅显示本次预测点，保留新旧误差数值对照。</p><p class='sub'>"+html.escape(m['created_local'])+" · C0400 / N025 · HoloLens 记录眼点 · 仅外部视角</p>"
 body+="<nav>"+''.join("<a href='#"+k+"'>"+k+"</a>" for k in dict.fromkeys(c['key'] for c in cards))+"</nav>"
 body+="<p>每组选择：本次 3D 误差最低、中位、最高，以及较上次改善最多、退步最多。极端案例用于定位问题；中位案例更接近典型误差水平。</p>"
 body+="<div class='legend'>"+''.join("<span style='color:"+COLORS[k]+"'>"+v+"</span>" for k,v in [('GT','★ GT'),('eye','＋ 设备记录眼点'),('headbox','▭ 训练头框'),('current','○ 本次预测'),('argmax','× 最高概率候选')])+"</div>"
 for key in dict.fromkeys(c['key'] for c in cards):
  result=next(v for v in summary['results'] if v['key']==key)
  body+="<section id='"+key+"'><h2>"+key+"</h2><p>权重 "+str(result['old_epoch'])+" → "+str(result['new_epoch'])+f" 轮 · Test 3D：{result['old_3d_cm']['mean']:.2f} → {result['new_3d_cm']['mean']:.2f} cm · 角度：{result['old_angle_deg']['mean']:.2f}° → {result['new_angle_deg']['mean']:.2f}°</p><div class='grid'>"
  for c in [x for x in cards if x['key']==key]:
   body+="<article class='card'><a href='"+c['case_id']+"/index.html'><img loading='lazy' src='"+c['case_id']+"/thumbnail.jpg?v=headbox2' alt='"+c['role_zh']+"案例的多视角热图'></a><div class='body'><span class='badge'>"+c['role_zh']+"</span><h3>"+f"{c['error_cm']:.2f} cm · {c['angle_deg']:.2f}°"+"</h3><p class='"+('good' if c['delta_3d_cm']<0 else 'bad')+"'>较上次 "+f"{c['delta_3d_cm']:+.2f} cm"+"</p><p class='sub'>"+html.escape(c['room'])+"</p><a href='"+c['case_id']+"/index.html'>打开 2D 热图与交互 3D →</a></div></article>"
  body+="</div></section>"
 body+="<footer>20 个案例，均来自 2026-10-26 23:00 EDT 固定的验证最优权重快照；训练继续。GT 不参与构造概率热图。<br><a href='selection.json'>选例清单</a> · <a href='artifact_checks.json'>产物核验</a></footer>"
 (root/'index.html').write_text("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>EgoBody 四组典型案例</title><style>"+STYLE+"</style></head><body><main>"+body+"</main></body></html>")
 save(root/'gallery.json',dict(status='complete',cases=cards,completed_utc=now()))
 for c in cards:
  for name in ['index.html','multiview.png','thumbnail.jpg','slices.png','slices.svg','scene.json','case_metadata.json','probabilities.npz']:
   p=root/c['case_id']/name;assert p.exists() and p.stat().st_size>100
 save(root/'artifact_checks.json',dict(status='passed',cases=len(cards),cases_per_split=5,records=audit,all_required_files_exist=True,source_sha256=sha(__file__),checked_utc=now()))
 print('GALLERY_COMPLETE',root/'index.html',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','render']);p.add_argument('--root',required=True);a=p.parse_args()
 if a.stage=='extract':extraction(a.root)
 else:render(a.root)
