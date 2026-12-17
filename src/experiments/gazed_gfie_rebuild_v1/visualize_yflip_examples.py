"""Visualize a user-requested Y-sign diagnostic, preserving the frozen benchmark."""
from pathlib import Path
import json,datetime,cv2,numpy as np,html
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/gazed_gfie_rebuild_v1'
VIZ=OUT/'yflip_examples_v1';VIZ.mkdir(exist_ok=True)
manifest={r['sample_id']:r for r in map(json.loads,(OUT/'manifest.jsonl').read_text().splitlines())}
records=[json.loads(l) for l in (OUT/'per_sample_metrics.jsonl').read_text().splitlines()]
metrics={r['sample_id']:r for r in records}
fx,fy,cx,cy=np.load(ROOT/'data/gfie_v1/CameraKinect.npy').astype(float)
selected=['test/scene24/0000','test/scene35/0000','test/scene55/0000','test/scene93/0000']
def project(x):
 x=np.asarray(x,float)
 return np.stack((fx*x[...,0]/x[...,2]+cx,fy*x[...,1]/x[...,2]+cy),axis=-1)
def unit(x):return np.asarray(x)/np.linalg.norm(x)
def angle(x,y):return float(np.degrees(np.arccos(np.clip(unit(x)@unit(y),-1,1))))
def draw(sid,flip):
 r=manifest[sid];m=metrics[sid];im=cv2.imread(r['image'])
 E=np.array(r['eye']);T=np.array(r['target']);pred=np.array(m['predicted_direction'])
 d=pred*[1,-1,1] if flip else pred
 origin=project(E);g_end=project(T);p_end=project(E+.55*d)
 cv2.rectangle(im,tuple(np.asarray(r['head_bbox'][:2],int)),tuple(np.asarray(r['head_bbox'][2:],int)),(30,220,255),3,cv2.LINE_AA)
 def arrow(a,b,c):
  a=tuple(np.rint(a).astype(int));b=tuple(np.rint(b).astype(int))
  cv2.line(im,a,b,(20,20,20),10,cv2.LINE_AA)
  cv2.arrowedLine(im,a,b,c,6,cv2.LINE_AA,tipLength=.10)
 arrow(origin,g_end,(80,235,100))
 arrow(origin,p_end,(255,195,40) if flip else (80,80,255))
 cv2.circle(im,tuple(np.rint(g_end).astype(int)),11,(80,235,100),3,cv2.LINE_AA)
 cv2.circle(im,tuple(np.rint(origin).astype(int)),9,(255,255,255),-1,cv2.LINE_AA)
 fname=sid.replace('/','__')+('__flip' if flip else '__original')+'.jpg'
 cv2.imwrite(str(VIZ/fname),im,[cv2.IMWRITE_JPEG_QUALITY,92])
 with np.load(OUT/'inputs'/(sid.replace('/','__')+'.npz')) as z:kp=z['pose_pixels'].copy()
 circles=''.join(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="5"/>' for x,y in kp)
 return dict(file=fname,angle=angle(d,T-E),keypoints_svg=circles,projected_eye=origin.tolist(),predicted_endpoint=p_end.tolist(),reference_endpoint=g_end.tolist(),direction=d.tolist())
cards=[];entries=[]
for sid in selected:
 a=draw(sid,False);b=draw(sid,True);r=manifest[sid]
 entries.append(dict(sample_id=sid,original=a,flip_y=b))
 cards.append(f'''
<section class="example"><div class="case-title"><h2>{sid}</h2><span>3D 角度误差：<b class="orig">{a['angle']:.1f}°</b> → <b class="flip">{b['angle']:.1f}°</b></span></div>
<div class="pair">
<figure><figcaption><span class="line orig"></span>原始预测 · {a['angle']:.1f}°</figcaption><div class="image-wrap"><img src="{a['file']}" alt="{sid} 原始预测与参考视线"><svg class="keypoints" viewBox="0 0 1920 1080">{a['keypoints_svg']}</svg></div></figure>
<figure><figcaption><span class="line flip"></span>仅翻转方向 Y · {b['angle']:.1f}°</figcaption><div class="image-wrap"><img src="{b['file']}" alt="{sid} 预测方向Y翻转后的对比"><svg class="keypoints" viewBox="0 0 1920 1080">{b['keypoints_svg']}</svg></div></figure>
</div></section>''')
pred=np.array([r['predicted_direction'] for r in records]);ref=np.array([r['reference_direction'] for r in records])
a=np.degrees(np.arccos(np.clip((pred*ref).sum(1),-1,1)))
b=np.degrees(np.arccos(np.clip((pred*[1,-1,1]*ref).sum(1),-1,1)))
stat=dict(n=len(records),original_mae=float(a.mean()),flip_y_mae=float(b.mean()),original_median=float(np.median(a)),flip_y_median=float(np.median(b)),improved=int((b<a).sum()),worsened=int((b>a).sum()),
 scope='Posthoc visualization diagnostic requested by user; no retraining, no axis search, no overwrite of frozen original metrics.',
 operation='Only direction component dy is negated. Origin, x/z, camera intrinsics, image, and reference unchanged.',
 projection='Common origin is raw GFIE reference eye; green points to annotated target; predicted ray is displayed at 0.55 m only for illustration. Scores are 3D angles.',
 selection='Four scene first frames from prior 10-frame smoke set; intentionally includes strong improvement, limited improvement, and degradation. Not a representative aggregate.',
 selected=entries,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(VIZ/'diagnostic.json').write_text(json.dumps(stat,indent=2))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GazeD：原始方向与 Y 翻转</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11151d;color:#eef2f7;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1600px;padding:28px 26px 48px;margin:auto}
h1{font-size:25px;margin:0 0 12px;font-weight:600}h2{font-size:17px;margin:0;font-weight:500}p{margin:8px 0}.sub{color:#b4becd;max-width:1100px}.legend{display:flex;gap:22px;flex-wrap:wrap;margin:20px 0}.legend span{display:inline-flex;align-items:center;gap:8px}
.line{display:inline-block;width:28px;height:4px;background:currentColor;vertical-align:middle;margin-right:6px}.gt{color:#64eb50}.orig{color:#ff5050}.flip{color:#28c3ff}.box{color:#ffdc1e}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.case-title{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:28px 0 10px}.example{border-top:1px solid #354052;padding-top:4px}figure{margin:0}figcaption{margin-bottom:7px}.image-wrap{position:relative}img{display:block;width:100%;height:auto}.keypoints{display:none;position:absolute;inset:0;width:100%;height:100%;fill:#ec9bff;stroke:#171321;stroke-width:2;pointer-events:none}
.show-pose .keypoints{display:block}label{display:inline-flex;gap:8px;align-items:center;margin-bottom:16px}input{width:17px;height:17px}.summary{padding:12px 0}.summary strong{font-size:19px}a{color:#91c6ff}@media(max-width:700px){main{padding:18px 12px}.pair{grid-template-columns:1fr}.case-title{align-items:flex-start;flex-direction:column}}
</style><main><h1>GazeD：原始预测与仅翻转 Y 分量</h1>
<p class="sub">同一帧、同一参考眼点。右图只把预测方向 (dx, dy, dz) 改为 (dx, −dy, dz)，不翻转图像或参考方向。标题中的误差均为三维方向夹角。</p>
<div class="legend"><span class="gt"><i class="line"></i>参考视线与目标点</span><span class="orig"><i class="line"></i>原始预测</span><span class="flip"><i class="line"></i>Y 翻转预测</span><span class="box">□ 头框</span><span>○ 白点：参考眼点</span></div>
<p class="sub">预测箭头显示眼点前方 0.55 m 处的投影，仅用于呈现方向；其端点不是预测注视目标，箭头长短不用于评价误差。绿色箭头连到真实标注目标。二维投影接近，也可能仍有明显三维深度方向误差。</p>
<label><input type="checkbox" id="poseToggle">显示输入的二维人体关键点（紫色）</label>
'''
page+=f'<div class="summary">完整测试集 {len(records):,} 帧 · 原始 <strong class="orig">{a.mean():.2f}°</strong> → 仅 Y 翻转 <strong class="flip">{b.mean():.2f}°</strong> <span class="sub">（事后诊断，不替代原始评测）</span></div>'
page+=''.join(cards)
page+='''<p class="sub">四个例子均取自此前流程检查中的录制首帧，包含改善和变差的情况。原始 checkpoint、预测和正式结果未改动。</p></main><script>document.getElementById('poseToggle').addEventListener('change',function(){document.body.classList.toggle('show-pose',this.checked)});</script></html>'''
(VIZ/'index.html').write_text(page)
print(json.dumps({k:v for k,v in stat.items() if k!='selected'},indent=2));print('PAGE',VIZ/'index.html')
