#!/usr/bin/env python3
"""Remote-only EgoBody device-eye / recorded / depth-surface diagnostic gallery."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[n]='1'
from pathlib import Path
import sys,json,math,csv,io,hashlib,html
from datetime import datetime,timezone
import numpy as np
import cv2
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(R/'src/scripts'))
import egobody_full_gt_20261021 as old
O=R/'outputs/egobody_device_gt_20261027/gap_cases'
SEL=json.loads((O/'selection.json').read_text())
PARAM=json.loads((old.OUT/'camera_parameters.json').read_text())
EXTR={'sub_1':'kinect_11to12_color.json','sub_2':'kinect_13to12_color.json','sub_3':'kinect_14to12_color.json','sub_4':'kinect_15to12_color.json'}
LABELS={'O':'原眼点（原 gaze origin）','E':'设备眼点（当前眼点代理）','R':'重算记录点','S':'实测深度表面交点'}
COLORS={'O':'#ffffff','E':'#ff9f32','R':'#ffe04b','S':'#ff53ce','ray':'#29e3ff'}
BINS={'10_20':'10–20 cm','20_50':'20–50 cm','50_100':'50–100 cm','ge100':'≥100 cm'}
h=lambda x:html.escape(str(x))
def dump(p,x): p.write_text(json.dumps(old.clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def fmt(v,n=2):return '缺失' if v is None else f'{v:.{n}f}'
def project(p,RT,K,w,he):
    c=RT[:3,:3]@np.asarray(p)+RT[:3,3]
    uv=(K@c)[:2]/c[2] if abs(c[2])>1e-12 else np.array([np.nan,np.nan])
    status='behind' if c[2]<=0 else 'inside' if 0<=uv[0]<w and 0<=uv[1]<he else 'outside'
    return dict(xyz_camera_m=c,uv_px=uv,status=status)
def clip2(a,b,w,he):
    a=np.asarray(a,float);b=np.asarray(b,float);d=b-a;lo=0.;hi=1.
    for p,q in [(-d[0],a[0]),(d[0],w-1-a[0]),(-d[1],a[1]),(d[1],he-1-a[1])]:
        if abs(p)<1e-12:
            if q<0:return None
        else:
            t=q/p
            if p<0:lo=max(lo,t)
            else:hi=min(hi,t)
    return [a+lo*d,a+hi*d] if lo<=hi else None
def segment(p0,p1,RT,K,w,he):
    a=RT[:3,:3]@p0+RT[:3,3];b=RT[:3,:3]@p1+RT[:3,3]
    if a[2]<.01 and b[2]<.01:return None
    if a[2]<.01:a=a+(.01-a[2])/(b[2]-a[2])*(b-a)
    elif b[2]<.01:b=b+(.01-b[2])/(a[2]-b[2])*(a-b)
    return clip2((K@a)[:2]/a[2],(K@b)[:2]/b[2],w,he)
def source_audit(row,idx,reader):
    times=[];eyes=[];heads=[];selected=None
    for i,v in enumerate(csv.reader(io.StringIO(reader.read('egocentric_gaze.zip',idx['gaze'][0]).decode('utf-8-sig')))):
        times.append(int(v[0]));eyes.append([float(x) for x in v[852:855]])
        heads.append(np.asarray(v[1:17],float).reshape(4,4)[:3,3])
        if i==row['device_csv_row_index']:selected=v
    k=row['device_csv_row_index'];T=np.asarray(idx['calibration']['cal_trans/holo_to_kinect12.json']['trans'],float)
    E=old.trans(np.asarray(heads[k])[None],T)[0];P=old.trans(np.asarray(eyes[k])[None],T)[0]
    d=old.unit(T[:3,:3]@old.unit(np.asarray(selected[856:859],float)))
    checks={'timestamp':int(selected[0])==int(row['gaze_timestamp_100ns']),
            'device_eye':bool(np.allclose(E,row['eye_device_master_m'],atol=1e-9,rtol=0)),
            'old_eye':bool(np.allclose(P,row['old_gaze_origin_master_m'],atol=1e-9,rtol=0)),
            'direction':bool(np.allclose(d,row['ray_unit_master'],atol=1e-9,rtol=0)),
            'distance':abs(float(selected[860])-row['recorded_distance_m'])<1e-10}
    assert all(checks.values()),checks
    eyes=np.asarray(eyes);order=np.argsort(np.asarray(times,dtype=np.int64),kind='stable')
    times=np.asarray(times,dtype=np.int64)[order];heads=np.asarray(heads)[order];eyes=eyes[order]
    pos=int(np.where(order==k)[0][0]);lo=hi=pos
    while lo>0 and np.all(np.abs(eyes[lo-1]-eyes[pos])<1e-9):lo-=1
    while hi+1<len(eyes) and np.all(np.abs(eyes[hi+1]-eyes[pos])<1e-9):hi+=1
    return dict(checks=checks,gaze_valid=float(selected[851]),csv_row_index=k,
        same_origin_run_rows=hi-lo+1,same_origin_elapsed_ms=float(times[pos]-times[lo])/1e4,
        same_origin_total_ms=float(times[hi]-times[lo])/1e4,
        head_displacement_since_same_origin_start_m=float(np.linalg.norm(heads[pos]-heads[lo])),
        note='原 gaze origin 连续数值完全相同只作诊断；本字段不能单独证明跟踪失效。')

CSS=r"""
:root{color-scheme:dark;--bg:#0b1019;--panel:#141d2a;--line:#2a394b;--muted:#a9bbcf;--cyan:#29e3ff}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#f0f5fa;font:15px/1.65 system-ui,-apple-system,"PingFang SC",sans-serif}main{max-width:1600px;margin:auto;padding:26px 28px 60px}h1{font-size:29px;line-height:1.35;margin:12px 0}h2{font-size:22px;margin:30px 0 12px}h3{font-size:18px;margin:8px 0}a{color:#81d8ff;text-decoration:none}a:hover{text-decoration:underline}.muted,small{color:var(--muted)}.nav,.toolbar,.legend,.metrics{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.nav{justify-content:space-between}.summary,.note,.metric,details{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 18px}.summary{margin:18px 0}.metrics{margin:14px 0}.metric{flex:1;min-width:150px}.metric strong{font-size:25px;display:block;line-height:1.4}.legend{padding:12px 0;gap:18px}.legend span{white-space:nowrap}label{cursor:pointer}.tools{position:sticky;top:0;z-index:3;background:#0b1019ed;border-bottom:1px solid var(--line);padding:9px 0;backdrop-filter:blur(10px)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:18px}.view,.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}.view header{padding:12px 14px}.toolbar button,button{background:#23344a;border:1px solid #4c657d;color:#fff;border-radius:6px;padding:7px 12px;cursor:pointer}.toolbar button:hover,button:hover{background:#345573}.toolbar button.active{background:#006d88}.canvas{width:100%;display:block;background:#05080d;touch-action:none;cursor:grab}.canvas:active{cursor:grabbing}.status{padding:8px 14px;font-size:13px;color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}.card img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#000;display:block}.card .body{padding:15px}.tag{font-size:12px;border:1px solid #57708a;border-radius:20px;padding:3px 9px;color:#ccddef}.warning{border-left:4px solid #ff9f32}.warn{color:#ffbe6f}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}th,td{border-bottom:1px solid var(--line);text-align:left;padding:9px 12px;vertical-align:top}th{color:#9fc4e4}summary{cursor:pointer;font-weight:600}details{margin-top:16px}code{font-size:12px;overflow-wrap:anywhere}dialog{background:var(--bg);color:white;border:1px solid #52708b;width:96vw;max-width:1800px;max-height:96vh;padding:12px;border-radius:12px}dialog::backdrop{background:#000c}dialog .canvas{max-height:80vh}.dialoghead{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:10px}.bucket-note{margin:0 0 14px;color:var(--muted)}footer{margin-top:28px;color:var(--muted);font-size:13px}.tablewrap{overflow-x:auto}@media(max-width:1000px){.cards{grid-template-columns:1fr 1fr}}@media(max-width:750px){main{padding:18px 12px}.grid,.cards{grid-template-columns:1fr}h1{font-size:24px}.tools{position:static}}
"""
JS=r"""
'use strict';
const data=JSON.parse(document.getElementById('case-data').textContent);
const NS='http://www.w3.org/2000/svg';
const color={O:'#ffffff',E:'#ff9f32',R:'#ffe04b',S:'#ff53ce',ray:'#29e3ff'};
let viewers=[];
function n(tag,attrs,parent,text){let e=document.createElementNS(NS,tag);for(let k in attrs)e.setAttribute(k,attrs[k]);if(text!==undefined)e.textContent=text;parent.appendChild(e);return e;}
function enabled(k){const e=document.getElementById('toggle-'+k);return !e||e.checked;}
function label(parent,x,y,str,c,scale,anchor){n('text',{x,y,fill:c,'font-size':14*scale,'font-weight':700,'font-family':'system-ui,sans-serif','paint-order':'stroke','stroke':'#000','stroke-width':3.5*scale,'stroke-linejoin':'round','text-anchor':anchor||'start'},parent,str);}
function fitBox(v,pts,minwidth){
 let valid=pts.filter(p=>p&&p.status==='inside').map(p=>p.uv_px);
 if(!valid.length)return [0,0,v.width,v.height];
 let xs=valid.map(p=>p[0]),ys=valid.map(p=>p[1]),ratio=v.width/v.height;
 let ww=Math.max(minwidth,Math.max(...xs)-Math.min(...xs)+130,(Math.max(...ys)-Math.min(...ys)+100)*ratio);
 ww=Math.min(v.width,ww);let hh=ww/ratio;
 let xx=(Math.max(...xs)+Math.min(...xs)-ww)/2,yy=(Math.max(...ys)+Math.min(...ys)-hh)/2;
 return [Math.max(0,Math.min(v.width-ww,xx)),Math.max(0,Math.min(v.height-hh,yy)),ww,hh];
}
class Viewer{
 constructor(svg,v,toolbar){this.svg=svg;this.v=v;this.box=[0,0,v.width,v.height];this.mode='full';this.toolbar=toolbar;this.drag=null;
 toolbar.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>this.setMode(b.dataset.mode));
 let b=toolbar.querySelector('[data-expand]');if(b)b.onclick=()=>expand(this);
 svg.addEventListener('wheel',e=>{e.preventDefault();let r=svg.getBoundingClientRect(),fx=(e.clientX-r.left)/r.width,fy=(e.clientY-r.top)/r.height;let [x,y,w,h]=this.box;let nw=Math.max(80,Math.min(v.width*1.5,w*Math.exp(e.deltaY*.001)));let nh=nw*v.height/v.width;this.box=[x+fx*(w-nw),y+fy*(h-nh),nw,nh];this.mode='custom';this.render();},{passive:false});
 svg.addEventListener('pointerdown',e=>{this.drag=[e.clientX,e.clientY,this.box.slice()];svg.setPointerCapture(e.pointerId);});
 svg.addEventListener('pointermove',e=>{if(!this.drag)return;let [x,y,b]=this.drag,r=svg.getBoundingClientRect();this.box=[b[0]-(e.clientX-x)*b[2]/r.width,b[1]-(e.clientY-y)*b[3]/r.height,b[2],b[3]];this.mode='custom';this.render();});
 svg.addEventListener('pointerup',()=>this.drag=null);svg.addEventListener('pointercancel',()=>this.drag=null);
 new ResizeObserver(()=>this.render()).observe(svg);viewers.push(this);this.render();
 }
 setMode(m){this.mode=m;this.box=m==='eye'?fitBox(this.v,[this.v.points.E,this.v.points.O],400):m==='target'?fitBox(this.v,[this.v.points.R,this.v.points.S],520):[0,0,this.v.width,this.v.height];this.render();}
 render(){
 let v=this.v,s=this.svg,box=this.box;let z=box[2]/Math.max(250,s.clientWidth);s.replaceChildren();s.setAttribute('viewBox',box.join(' '));s.setAttribute('aria-label',v.camera+'，'+this.mode+'，可缩放拖动');
 n('image',{href:v.image,x:0,y:0,width:v.width,height:v.height},s);
 this.toolbar.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===this.mode));
 if(enabled('box')&&v.head_box){let b=v.head_box;n('rect',{x:b[0],y:b[1],width:b[2],height:b[3],fill:'none',stroke:'#8cff97','stroke-width':1.5*z,'stroke-dasharray':7*z+' '+5*z},s);}
 if(enabled('ray')&&v.ray_segment){let [a,b]=v.ray_segment;n('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'#0009','stroke-width':5*z},s);n('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color.ray,'stroke-width':2*z},s);
 let dx=b[0]-a[0],dy=b[1]-a[1],nn=Math.hypot(dx,dy);if(nn>1e-4){let ux=dx/nn,uy=dy/nn;for(let t of [.5,.82]){let x=a[0]+dx*t,y=a[1]+dy*t;n('path',{d:'M '+(x-ux*10*z-uy*5*z)+' '+(y-uy*10*z+ux*5*z)+' L '+x+' '+y+' L '+(x-ux*10*z+uy*5*z)+' '+(y-uy*10*z-ux*5*z),fill:'none',stroke:color.ray,'stroke-width':2*z},s);}}}
 if(enabled('perturb')){v.perturbed.forEach((p,i)=>{if(!p||p.status!=='inside')return;let [x,y]=p.uv_px,c=p.jump?'#ff7777':'#8cff97';n('circle',{cx:x,cy:y,r:3*z,fill:c,stroke:'#000','stroke-width':z},s);label(s,x+5*z,y-4*z,String(i+1),c,z*.8);});}
 for(let k of ['O','E','R','S']){
 if(!enabled(k))continue;let p=v.points[k];if(!p||p.status==='behind')continue;let [x,y]=p.uv_px;if(!Number.isFinite(x)||!Number.isFinite(y))continue;
 if(p.status==='outside'){
 if(this.mode!=='full')continue;
 let cx=v.width/2,cy=v.height/2,dx=x-cx,dy=y-cy;
 let t=Math.min((v.width/2-28*z)/Math.max(Math.abs(dx),1e-6),(v.height/2-28*z)/Math.max(Math.abs(dy),1e-6));x=cx+dx*t;y=cy+dy*t;
 let ang=Math.atan2(dy,dx),ux=Math.cos(ang),uy=Math.sin(ang);
 n('path',{d:'M '+(x+8*z*ux)+' '+(y+8*z*uy)+' L '+(x-6*z*ux+5*z*uy)+' '+(y-6*z*uy-5*z*ux)+' L '+(x-6*z*ux-5*z*uy)+' '+(y-6*z*uy+5*z*ux)+' Z',fill:color[k],stroke:'#000','stroke-width':z},s);
 label(s,x-12*z*ux,y-12*z*uy,k+' 画外',color[k],z,x>cx?'end':'start');continue;
 }
 let g=n('g',{},s),r=6*z,c=color[k];
 if(k==='O'){n('path',{d:'M '+(x-r)+' '+y+' H '+(x+r)+' M '+x+' '+(y-r)+' V '+(y+r),stroke:'#000','stroke-width':5*z},g);n('path',{d:'M '+(x-r)+' '+y+' H '+(x+r)+' M '+x+' '+(y-r)+' V '+(y+r),stroke:c,'stroke-width':2*z},g);}
 if(k==='E')n('path',{d:'M '+x+' '+(y-r)+' L '+(x+r)+' '+y+' L '+x+' '+(y+r)+' L '+(x-r)+' '+y+' Z',fill:c,stroke:'#000','stroke-width':1.5*z},g);
 if(k==='R')n('circle',{cx:x,cy:y,r,fill:'none',stroke:'#000','stroke-width':5*z},g),n('circle',{cx:x,cy:y,r,fill:'none',stroke:c,'stroke-width':2.5*z},g);
 if(k==='S')n('rect',{x:x-r,y:y-r,width:2*r,height:2*r,fill:'none',stroke:'#000','stroke-width':5*z},g),n('rect',{x:x-r,y:y-r,width:2*r,height:2*r,fill:'none',stroke:c,'stroke-width':2.5*z},g);
 let off={O:[-19,-18],E:[18,24],R:[18,-18],S:[18,24]}[k],lx=x+off[0]*z,ly=y+off[1]*z;
 n('line',{x1:x,y1:y,x2:lx,y2:ly-4*z,stroke:c,'stroke-width':z},g);label(g,lx,ly,k,c,z,k==='O'?'end':'start');
 }
 }
}
function buttons(expandButton){return '<button data-mode="full">全景</button><button data-mode="eye">眼点局部</button><button data-mode="target">目标局部</button>'+(expandButton?'<button data-expand>放大视图 ↗</button>':'');}
const grid=document.getElementById('views');
for(let v of data.views){
 let card=document.createElement('section');card.className='view';
 let hd=document.createElement('header');let title=document.createElement('h3');title.textContent=v.camera+' · '+v.width+' × '+v.height;hd.appendChild(title);
 let toolbar=document.createElement('div');toolbar.className='toolbar';toolbar.innerHTML=buttons(true);hd.appendChild(toolbar);card.appendChild(hd);
 let svg=document.createElementNS(NS,'svg');svg.classList.add('canvas');svg.setAttribute('style','aspect-ratio:'+v.width+'/'+v.height);svg.setAttribute('role','img');card.appendChild(svg);
 let st=document.createElement('div');st.className='status';let words={inside:'画内',outside:'画外（边缘箭头仅指示方向）',behind:'相机后方（不画伪投影）'};
 st.textContent=Object.entries(v.points).map(([k,p])=>k+': '+words[p.status]).join('　');card.appendChild(st);grid.appendChild(card);new Viewer(svg,v,toolbar);
}
document.querySelectorAll('.toggle').forEach(e=>e.addEventListener('change',()=>viewers.forEach(v=>v.render())));
document.querySelectorAll('[data-all-mode]').forEach(b=>b.onclick=()=>viewers.forEach(v=>v.setMode(b.dataset.allMode)));
function expand(src){
 let dlg=document.getElementById('enlarge');dlg.replaceChildren();
 let hd=document.createElement('div');hd.className='dialoghead';let title=document.createElement('strong');title.textContent=src.v.camera+' · 滚轮缩放 / 拖动平移';hd.appendChild(title);
 let toolbar=document.createElement('div');toolbar.className='toolbar';toolbar.innerHTML=buttons(false);hd.appendChild(toolbar);
 let close=document.createElement('button');close.textContent='关闭 ×';close.onclick=()=>dlg.close();hd.appendChild(close);dlg.appendChild(hd);
 let svg=document.createElementNS(NS,'svg');svg.classList.add('canvas');svg.style.aspectRatio=src.v.width+'/'+src.v.height;dlg.appendChild(svg);
 dlg.showModal();let vv=new Viewer(svg,src.v,toolbar);vv.box=src.box.slice();vv.mode=src.mode;vv.render();dlg.onclose=()=>{viewers=viewers.filter(v=>v!==vv);};
}
"""
STABILITY='在与中心方向垂直的两条轴上，各偏转 −2°、−1°、+1°、+2°（共 8 条）。以中心表面交点为参照，偏转交点位移 >10 cm 记为跳变；有效交点中严格超过一半跳变才剔除。缺失交点不计入分母；0 个有效交点不触发剔除，但标为证据缺失。'
def legend():
    return '<div class="legend">'+''.join(f'<span style="color:{COLORS[k]}">{symbol} {k} · {LABELS[k]}</span>' for k,symbol in [('O','＋'),('E','◆'),('R','○'),('S','□')])+'<span style="color:#29e3ff">➜ 从 E 出发的 gaze 射线</span></div>'
def htmlpage(title,body,child=False,scriptdata=None):
    prefix='../' if child else ''
    text='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+h(title)+'</title><link rel="stylesheet" href="'+prefix+'gallery.css"><body><main>'+body+'</main>'
    if scriptdata:
        text+='<dialog id="enlarge"></dialog><script id="case-data" type="application/json">'+json.dumps(old.clean(scriptdata),ensure_ascii=False,allow_nan=False).replace('</','<\\/')+'</script><script src="../gallery.js"></script>'
    return text+'</body></html>'
def pointtable(points):
    return '<div class="tablewrap"><table><tr><th>标记</th><th>X / m</th><th>Y / m</th><th>Z / m</th></tr>'+''.join('<tr><td>'+k+' · '+LABELS[k]+'</td>'+''.join(f'<td>{x:.6f}</td>' for x in p)+'</tr>' for k,p in points.items())+'</table></div>'
def render_case(c,ci,reader):
    row=c['row'];idx=old.load_index(row['recording']);folder=O/c['case_id'];folder.mkdir(exist_ok=True)
    points={k:np.asarray(row[field],float) for k,field in [('O','old_gaze_origin_master_m'),('E','eye_device_master_m'),('R','recorded_point_master_m'),('S','recovered_point_master_m')]}
    direction=np.asarray(row['ray_unit_master']);rd=row['recorded_distance_m'];sd=row['recovered_distance_m'];L=max(rd,sd)*1.08+.1
    assert np.allclose(points['E']+rd*direction,points['R'],atol=1e-8)
    assert np.allclose(points['E']+sd*direction,points['S'],atol=1e-8)
    assert abs(np.linalg.norm(points['R']-points['S'])-row['recorded_surface_gap_m'])<1e-8
    src=source_audit(row,idx,reader);views=[];errors=[];preview=None;best=-1
    for cam,e in sorted(idx['rgb'][str(row['frame'])].items()):
        if cam!='master' and 'cal_trans/'+EXTR[cam] not in idx['calibration']:continue
        params=PARAM[f'kinect_cam_params/kinect_{cam}/Color.json'];K=np.asarray(params['camera_mtx'],float);dist=np.asarray(params['k'],float)
        T=np.eye(4) if cam=='master' else np.asarray(idx['calibration']['cal_trans/'+EXTR[cam]]['trans'],float);RT=np.linalg.inv(T)
        raw=reader.read('kinect_color.zip',e);im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);assert im is not None
        he,w=im.shape[:2];im=cv2.undistort(im,K,dist,None,K)
        path=folder/f'{cam}.jpg';assert cv2.imwrite(str(path),im,[cv2.IMWRITE_JPEG_QUALITY,94])
        ps={k:project(p,RT,K,w,he) for k,p in points.items()}
        camera_pts=np.asarray(list(points.values()))@RT[:3,:3].T+RT[:3,3]
        cvp,_=cv2.projectPoints(camera_pts,np.zeros(3),np.zeros(3),K,np.zeros_like(dist))
        err=float(np.max(np.abs(cvp[:,0]-np.asarray([p['uv_px'] for p in ps.values()]))));assert err<1e-4,(cam,err);errors.append(err)
        pert=[None if p['point_master_m'] is None else dict(project(p['point_master_m'],RT,K,w,he),jump=p['jump']) for p in row['perturbation']]
        z=ps['E']['xyz_camera_m'][2];uv=ps['E']['uv_px'];box=None
        if z>0:
            bw=K[0,0]*.30/z;bh=K[1,1]*.30/z;box=[uv[0]-.5*bw,uv[1]-.4*bh,bw,bh]
        line=segment(points['E'],points['E']+L*direction,RT,K,w,he)
        v=dict(camera=cam,width=w,height=he,image=f'{cam}.jpg',source_member=e[-1],K=K,distortion=dist,master_to_rgb=RT,points=ps,ray_segment=line,ray_length_m=L,head_box=box,perturbed=pert,projection_check_max_px=err)
        views.append(v)
        score=sum(p['status']=='inside' for p in ps.values())
        if score>best:
            best=score;preview=im.copy()
            if line is not None:cv2.line(preview,tuple(np.rint(line[0]).astype(int)),tuple(np.rint(line[1]).astype(int)),(255,220,30),4,cv2.LINE_AA)
            for k,p in ps.items():
                if p['status']!='inside':continue
                uv=np.rint(p['uv_px']).astype(int);bgr={'O':(255,255,255),'E':(50,159,255),'R':(75,224,255),'S':(206,83,255)}[k]
                cv2.circle(preview,tuple(uv),10,(0,0,0),6,cv2.LINE_AA);cv2.circle(preview,tuple(uv),10,bgr,3,cv2.LINE_AA)
                delta={'O':(-36,-25),'E':(22,30),'R':(22,-25),'S':(22,30)}[k];pos=tuple(uv+delta)
                cv2.putText(preview,k,pos,cv2.FONT_HERSHEY_SIMPLEX,.9,(0,0,0),6,cv2.LINE_AA);cv2.putText(preview,k,pos,cv2.FONT_HERSHEY_SIMPLEX,.9,bgr,2,cv2.LINE_AA)
            preview_camera=cam
    assert views
    cv2.imwrite(str(folder/'preview.jpg'),cv2.resize(preview,(768,round(preview.shape[0]*768/preview.shape[1]))),[cv2.IMWRITE_JPEG_QUALITY,90])
    payload=old.clean(dict(selection=c,row=row,points_master_m=points,views=views,source_audit=src,preview_camera=preview_camera,
        coordinate_frame='master Kinect RGB; meters',image_policy='official RGB undistorted using original K; aspect ratio preserved; no image mirrored',
        ray_policy='E+t*d, 0<=t<=1.08*max(recorded_distance,surface_distance)+0.1m; near-camera and frame clipped',
        overlay_note='投影不做遮挡隐藏；即使在画内，点也可能被前景遮挡。箭头仅表示画外方向，不是被截断后的实际点。',
        head_box_policy='可选设备投影框；30cm x 30cm；E位于框内(0.5,0.4)；不是官方标注'))
    dump(folder/'case.json',payload)
    prev=SEL['cases'][ci-1]['case_id'] if ci else None;nxt=SEL['cases'][ci+1]['case_id'] if ci+1<len(SEL['cases']) else None
    nav='<nav class="nav"><a href="../index.html">← 12 例总览</a><div>'+ (f'<a href="../{prev}/index.html">上一例</a>　' if prev else '')+(f'<a href="../{nxt}/index.html">下一例 →</a>' if nxt else '')+'</div></nav>'
    body=nav+f'<p class="muted">EgoBody · 差值区间 {BINS[c["bucket"]]} · 第 {ci+1} / 12 例</p><h1>{h(c["room"])} · frame {row["frame"]}</h1><div class="muted">{h(row["recording"])}</div>'
    body+='<div class="metrics">'+''.join('<div class="metric"><small>'+a+'</small><strong>'+b+'</strong></div>' for a,b in [
        ('记录点 ↔ 表面交点',f'{row["recorded_surface_gap_m"]*100:.2f} cm'),
        ('原眼点 ↔ 设备眼点',f'{row["old_eye_to_device_m"]*100:.2f} cm'),
        ('记录距离 / 交点距离',f'{rd:.3f} / {sd:.3f} m'),
        ('旧规则跳变 / 有效交点',f'{row["jump_count"]} / {row["valid_perturbation_hits"]}')])+'</div>'
    relation='更远（在表面交点之后）' if rd>sd else '更近（在表面交点之前）'
    body+='<div class="note">R 和 S 都在从设备眼点 E 出发的同一条射线上；本例记录点比表面交点'+relation+'。最近交点支持相机：'+h(', '.join(row['first_hit_support_cameras']))+'。RGB / gaze 时间差 '+fmt(row['gaze_rgb_delta_ms'],3)+' ms。<br><span class="muted">设备点是眼点代理，非独立真实眼球中心标注。图中仅有观测与几何，无训练预测。投影不做遮挡隐藏，画内不代表可见。</span></div>'
    if row['old_eye_to_device_m']>.1:
        body+='<p class="note warning">眼点差异较大：'+fmt(row['old_eye_to_device_m']*100)+' cm。原 gaze origin 在该 CSV 邻近连续 '+str(src['same_origin_run_rows'])+' 行保持相同，至本帧已持续 '+fmt(src['same_origin_elapsed_ms'])+' ms；期间设备平移 '+fmt(src['head_displacement_since_same_origin_start_m']*100)+' cm。这是原始数值诊断，不能单凭此确定原因。</p>'
    body+='<section class="tools">'+legend()+'<div class="toolbar">'+''.join('<label><input class="toggle" type="checkbox" id="toggle-'+k+'" checked> '+k+'</label>' for k in ['O','E','R','S','ray'])+'<label><input class="toggle" type="checkbox" id="toggle-box">设备头框</label><label><input class="toggle" type="checkbox" id="toggle-perturb">8 个偏转交点</label><button data-all-mode="full">全部全景</button><button data-all-mode="eye">全部眼点局部</button><button data-all-mode="target">全部目标局部</button></div></section>'
    body+='<p class="muted">去畸变 RGB，保留原宽高比。滚轮缩放、拖动平移；点击“放大视图”查看大图。白色 O 与橙色 E 可能只相差数个像素，可关闭其中一个对照。</p><div class="grid" id="views"></div>'
    body+='<details><summary>3D 坐标与原始记录核对（单位 m）</summary>'+pointtable(points)+'<p>方向 d = '+h(np.array2string(direction,precision=6))+'；R = E + '+fmt(rd,6)+' d；S = E + '+fmt(sd,6)+' d。</p><p>CSV 行号（从 0 起）'+str(src['csv_row_index'])+'，有效标志 '+str(src['gaze_valid'])+'。原始时间戳、设备位置、原眼点、方向、记录距离：全部重新核对通过。</p><p>同值 origin 连续 '+str(src['same_origin_run_rows'])+' 行，总时长 '+fmt(src['same_origin_total_ms'])+' ms；至本帧已持续 '+fmt(src['same_origin_elapsed_ms'])+' ms。</p></details>'
    body+='<details><summary>旧稳定性诊断：'+str(row['jump_count'])+' / '+str(row['valid_perturbation_hits'])+' 跳变，'+('触发剔除' if row['jump_count']*2>row['valid_perturbation_hits'] else '不触发剔除')+'</summary><p>'+STABILITY+'</p><p>本例缺失 '+str(row['missing_perturbation_hits'])+' 个偏转交点；证据级别 '+row['stability_evidence']+'。绿色小点为未跳变、红色小点为跳变；编号对应下表。</p><table><tr><th>编号</th><th>轴 / 偏转</th><th>沿射线距离 m</th><th>相对中心交点位移 cm</th><th>>10 cm 跳变</th></tr>'
    for j,p in enumerate(row['perturbation']):
        body+='<tr><td>'+str(j+1)+'</td><td>'+p['axis']+' / '+str(p['angle_deg'])+'°</td><td>'+fmt(p['distance_m'],4)+'</td><td>'+fmt(None if p['distance_to_reference_m'] is None else p['distance_to_reference_m']*100)+'</td><td>'+('缺失' if p['jump'] is None else '是' if p['jump'] else '否')+'</td></tr>'
    body+='</table></details><details><summary>各视角投影坐标 / 状态</summary><div class="tablewrap"><table><tr><th>相机</th><th>标记</th><th>u, v / px</th><th>相机 Z / m</th><th>状态</th></tr>'
    for v in views:
        for k,p in v['points'].items():body+='<tr><td>'+v['camera']+'</td><td>'+k+'</td><td>'+', '.join(fmt(x) for x in p['uv_px'])+'</td><td>'+fmt(p['xyz_camera_m'][2],4)+'</td><td>'+{'inside':'画内','outside':'画外','behind':'相机后方'}[p['status']]+'</td></tr>'
    body+='</table></div><p>相机去畸变与投影使用相同 K；外参为官方 camera→master 的逆。矩阵投影与 OpenCV projectPoints 交叉检查，最大差 '+f'{max(errors):.2e}'+' px。</p><p>可选设备头框由 30 × 30 cm 尺寸投影生成，设备点位于框内 (0.5, 0.4)，不是数据集官方框。</p></details>'
    body+='<footer><a href="case.json">完整本例几何与投影 JSON</a> · <a href="../selection.json">抽样清单与协议</a> · <a href="../../index.html">完整差值分布</a></footer>'
    (folder/'index.html').write_text(htmlpage(c['case_id']+' · EgoBody 几何诊断',body,True,payload))
    return dict(case_id=c['case_id'],sample=row['case_id'],room=c['room'],gap_cm=row['recorded_surface_gap_m']*100,eye_offset_cm=row['old_eye_to_device_m']*100,
        views=len(views),max_projection_error_px=max(errors),source_audit=src,
        statuses={v['camera']:{k:p['status'] for k,p in v['points'].items()} for v in views})

def main():
    (O/'gallery.css').write_text(CSS);(O/'gallery.js').write_text(JS)
    reader=old.ArchiveReader();audits=[]
    try:
        for i,c in enumerate(SEL['cases']):
            a=render_case(c,i,reader);audits.append(a);print(json.dumps(a,ensure_ascii=False),flush=True)
    finally:reader.close()
    body='<nav class="nav"><a href="../index.html">← 完整 GT 差值分布</a><span class="tag">设备眼点 · 无扰动 · 外部多视角</span></nav><h1>记录点与表面交点相差超过 10 cm：12 例诊断</h1><p class="muted">每区间 3 例 · 不同房间与录制 · 来自新设备眼点重算结果 · 排除 seminar_h52</p>'
    body+=legend()+'<div class="summary"><strong>如何看：</strong>进入一例后，先看“眼点局部”核对 O / E 是否落在人头附近，再看“目标局部”检查 R / S 对应的物体；每张图均可放大、缩放、拖动。画外点标为边缘箭头，相机后方明确列出；投影不做遮挡隐藏。<br><strong>抽样：</strong>对 gap >10 cm 且两点均存在的样本，用 seed 20261027 随机打乱，每区间取不同房间、不同录制的前三例；不根据图像可见性、稳定性或眼点差异挑选。</div>'
    body+='<details open><summary>旧稳定性筛选是什么？</summary><p>'+STABILITY+'</p><p>该规则独立于“记录点与中心表面交点距离 <10 cm”，也不是 N025 候选点坐标扰动。本次新 GT 分布与本页抽样均未应用此筛选。12 例恰好都没有触发严格多数跳变，说明两点差值大并不等同于局部射线不稳定；不能据此估计全量稳定比例。</p></details>'
    for b,label in BINS.items():
        body+='<h2>'+label+'</h2><p class="bucket-note">本区间可抽样 '+f'{SEL["pool_counts"][b]:,}'+' 例；展示 3 例。区间采用左闭右开，第一档另外要求严格 >10 cm。</p><div class="cards">'
        for c,a in zip(SEL['cases'],audits):
            if c['bucket']!=b:continue
            row=c['row'];body+='<a class="card" href="'+c['case_id']+'/index.html"><img loading="lazy" src="'+c['case_id']+'/preview.jpg" alt="'+h(c['room'])+' 几何缩略图"><div class="body"><span class="tag">'+c['case_id']+' · '+str(a['views'])+' 视角</span><h3>'+h(c['room'])+'</h3><strong>两点相差 '+fmt(a['gap_cm'])+' cm</strong><br><span class="'+('warn' if a['eye_offset_cm']>10 else 'muted')+'">原眼点与设备点相差 '+fmt(a['eye_offset_cm'])+' cm</span><p class="muted">frame '+str(row['frame'])+' · 偏转跳变 '+str(row['jump_count'])+'/'+str(row['valid_perturbation_hits'])+'<br><code>'+h(row['recording'])+'</code></p></div></a>'
        body+='</div>'
    body+='<footer>图像和数据均在 5090 服务器，页面通过 SSH 转发查看。无训练预测，无新训练或数据划分。<br><a href="selection.json">原始抽样清单</a> · <a href="verification.json">几何、投影与文件校验</a></footer>'
    (O/'index.html').write_text(htmlpage('EgoBody · 12 例眼点与 gaze 诊断',body))
    files=list(O.glob('*/*.jpg'));assert len(audits)==12;assert len(files)==sum(a['views'] for a in audits)+12
    dump(O/'verification.json',dict(status='complete',created_utc=datetime.now(timezone.utc).isoformat(),cases=audits,
        case_count=len(audits),view_count=sum(a['views'] for a in audits),image_count=len(files),max_projection_error_px=max(a['max_projection_error_px'] for a in audits),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection_sha256=hashlib.sha256((O/'selection.json').read_bytes()).hexdigest(),
        source_checks='All 12 source CSV timestamps, eye positions, direction and recorded distance agree with new GT records',
        geometry_checks='R=E+r*d; S=E+t*d; Euclidean gap matches; matrix projections vs OpenCV agree <1e-4 px',
        browser_visual_check='pending'))
    print('COMPLETE',len(audits),'cases',sum(a['views'] for a in audits),'views',flush=True)
if __name__=='__main__':main()
