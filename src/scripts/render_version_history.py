"""Build a self-contained, server-only SVG/HTML version lineage snapshot."""
import html,json,unicodedata,datetime
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/version_history_v1'
NODES=json.loads((OUT/'versions.json').read_text())['versions']
COLORS={'done':'#157da4','diagnostic':'#8060a7','running':'#bd790a','cancelled':'#92969e','planned':'#88979e'}
LABEL={'done':'已完成训练','diagnostic':'诊断／复评','running':'运行中','cancelled':'已取消继续','planned':'未执行'}
LANES={'V1':0,'V2':0,'PU':0,'A0':0,'A1':0,'A3':0,'S2':0,'W1':0,'W2':0,'W5':0,'FUTURE':0,
'PM':1,'GEO':2,'MASK':2,'UA0':3,'UA1':3,'UA2':3,'D0':4,'D1':4,'D2':4,'LOS':5,'E1':6,
'GRID':5,'A4':5,'A5':5,'P0':6,'S1':2,'S1344':2,'S3':3,'S4':4,'S5':6,'OLDSEM':5,
'DIAG':7,'C20':7,'WSE':7,'W3':5,'W4':5}
def esc(x):return html.escape(str(x),quote=True)
def wrap(s,limit=140):
    lines=[];line='';length=0
    for c in s:
        w=2 if unicodedata.east_asian_width(c) in 'WF' else 1
        if length+w>limit:lines.append(line);line='';length=0
        line+=c;length+=w
    if line:lines.append(line)
    return lines
layout={};y=70;phase=0;headers=[]
for n in NODES:
    if phase!=n['phase']:
        phase=n['phase'];headers.append((y,phase));y+=58
    a=wrap(n['changes']);b=wrap(n['result'])
    h=76+20*len(a)+19*len(b)
    layout[n['id']]=dict(x=48+29*LANES[n['id']],y=y,h=h,a=a,b=b)
    y+=h+14
W,H=1450,y+36
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="37个主要版本、诊断和取消分支的继承关系">'
     '<style>text{font-family:Inter,"Microsoft YaHei","Noto Sans CJK SC",sans-serif}.edge{fill:none;stroke:#a2b1c4;stroke-width:2;opacity:.7}.node{cursor:pointer}.muted{opacity:.14}.focus{stroke:#027ea7;stroke-width:3.5;opacity:1}.node rect{fill:#fff;stroke:#d7e0e9}.node:hover rect{stroke:#067c9d;stroke-width:2}</style>'
     '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0L10,5L0,10" fill="#8b9bad"/></marker></defs>'
     f'<rect width="{W}" height="{H}" fill="#f6f8fb"/>']
for yy,ph in headers:
    title={1:'01  早期工程／两类架构',2:'02  方向 A 系列／语义 S 系列',3:'03  诊断 → W 系列 → 表面候选'}[ph]
    svg.append(f'<rect x="298" y="{yy}" width="1124" height="40" rx="8" fill="#e5edf5"/><text x="315" y="{yy+27}" fill="#18394f" font-size="19" font-weight="700">{title}</text>')
for n in NODES:
    t=layout[n['id']]
    for k,p in enumerate(n['parent']):
        s=layout[p];x1,y1=s['x'],s['y']+28;x2,y2=t['x'],t['y']+28
        # Branches curve entirely in the left-hand git graph ribbon; never through a text card.
        ym=y2-38
        path=f'M{x1},{y1+7} L{x1},{ym-20} Q{x1},{ym} {(x1+x2)/2},{ym+4} Q{x2},{ym+8} {x2},{y2-9}'
        dash=' stroke-dasharray="5 4"' if k else ''
        svg.append(f'<path class="edge" data-parent="{p}" data-child="{n["id"]}" d="{path}"{dash} marker-end="url(#arrow)"/>')
for n in NODES:
    t=layout[n['id']];x,yy,h=t['x'],t['y'],t['h'];c=COLORS[n['status']]
    svg.append(f'<g class="node" id="v-{n["id"]}" data-id="{n["id"]}" tabindex="0"><title>{esc(n["title"]+"；证据："+n["path"])}</title>')
    svg.append(f'<circle cx="{x}" cy="{yy+28}" r="8" fill="{c}" stroke="white" stroke-width="2"/>')
    svg.append(f'<line x1="{x+10}" y1="{yy+28}" x2="297" y2="{yy+28}" stroke="{c}" stroke-dasharray="2 4" opacity=".25"/>')
    svg.append(f'<rect x="300" y="{yy}" width="1120" height="{h}" rx="10"/><rect x="300" y="{yy}" width="5" height="{h}" rx="2" style="fill:{c};stroke:none"/>')
    svg.append(f'<text x="320" y="{yy+28}" fill="#17384a" font-size="18" font-weight="700">{esc(n["title"])}</text>')
    svg.append(f'<text x="1400" y="{yy+27}" text-anchor="end" fill="{c}" font-size="13">{esc(n["id"]+" · "+LABEL[n["status"]+""]+" · "+n["scope"])}</text>')
    ty=yy+53
    for line in t['a']:svg.append(f'<text x="320" y="{ty}" fill="#304d60" font-size="14.5">{esc(line)}</text>');ty+=20
    for line in t['b']:svg.append(f'<text x="320" y="{ty}" fill="#1c6b81" font-size="14.2">{esc(line)}</text>');ty+=19
    parent='＋'.join(n['parent']) or '起点'
    svg.append(f'<text x="320" y="{yy+h-11}" fill="#66798a" font-size="12.5">← {esc(parent)}　｜　{esc(n["path"])}</text></g>')
svg.append('</svg>')
graphic=''.join(svg);(OUT/'version_graph.svg').write_text(graphic)
status=[]
for fold in ['Commons','Kitchen','Lab','Shop']:
    d=ROOT/'outputs/W5_surface_wse_s2_v1'/fold/'seed42/W5';p=d/'run.json';e=d/'evaluation/metrics.json'
    v=json.loads(p.read_text()) if p.exists() else {}
    label='评价完成' if e.exists() else ('训练完成，待评价' if v.get('status')=='complete' else ('训练第 '+str(v.get('epoch'))+' 轮' if v else '候选已准备，等待训练'))
    status.append(dict(fold=fold,label=label,epoch=v.get('epoch'),status=v.get('status','pending')))
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
snapshot=dict(generated_at_utc=stamp,folds=status);(OUT/'status_snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2))
chips=''.join(f'<span class="chip" style="--c:{v}">{LABEL[k]}</span>' for k,v in COLORS.items())
cards=''.join(f'<div class="stat"><b>{s["fold"]}</b><span>{s["label"]}</span></div>' for s in status)
main=['V1','V2','PU','A0','A1','A3','S2','W1','W2','W5']
buttons=' <span class="arrow">→</span> '.join(f'<button onclick="jump(\'{i}\')">{i}</button>' for i in main)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3DCVGTE · 版本开发图</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f6f8fb;color:#17384a;font-family:system-ui,"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:32px 28px}h1{font-size:30px;margin:5px 0 12px}h2{font-size:20px;margin:12px 0}p{line-height:1.7;margin:9px 0}.eyebrow{color:#37839b;font-size:13px;letter-spacing:2px}.sub{color:#5a7181}header{background:white;padding:28px;border:1px solid #dde6ed;border-radius:16px}.toolbar{position:sticky;top:0;z-index:4;background:#f6f8fbf2;padding:12px 4px;border-bottom:1px solid #dce4eb;backdrop-filter:blur(8px)}button,a.btn{border:1px solid #bdd2df;background:white;border-radius:7px;padding:7px 11px;color:#25566e;text-decoration:none;cursor:pointer;font:inherit;font-size:13px}button:hover{background:#e5f3f8}.chip{display:inline-block;margin-right:16px;font-size:13px}.chip:before{content:"";display:inline-block;width:9px;height:9px;background:var(--c);border-radius:50%;margin-right:6px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:18px 0}.stat{border:1px solid #d9e5ee;background:#f6fafc;padding:13px;border-radius:9px;display:flex;flex-direction:column;gap:7px;font-size:14px}.stat span{color:#5b7181}.notice{border-left:4px solid #e4b25e;padding:8px 14px;background:#fffaf0;font-size:14px}.arrow{color:#96a8b6}.graph{overflow-x:auto}svg{width:100%;min-width:1050px;display:block}.footer{font-size:13px;color:#607584}a{color:#087b9a}#selection{font-size:13px;color:#527384;display:inline-block;margin-left:15px}nav{margin-top:14px;line-height:3}@media(max-width:800px){main{padding:16px}header{padding:18px}.stats{grid-template-columns:repeat(2,1fr)}}@media print{.toolbar{position:static}svg{width:100%}button{display:none}}</style>
<main><header><div class="eyebrow">3D GAZE · RESEARCH LINEAGE</div><h1>版本开发图：每一步从哪里来，改了什么</h1>
<p class="sub">37个主要版本与研究分支 · 截至2026-10-14 · 所有文件保存在5090服务器</p>
<p>主线从「先跑通」走到「方向融合」，再到「语义表征」，现在重点检验：<b>让候选真正铺在物体表面后，打分器是否能选对目标。</b></p>
<nav>__MAIN__</nav>
<div class="notice"><b>箭头不是训练权重继承。</b> 它表示配置、代码或设计来源；大部分新实验使用相同种子重新初始化。虚线是第二来源。训练、诊断、取消、设想分别标注，不能把候选覆盖率当定位准确率。</div>
<h2>本次新增 W5：W1权重＋W2视锥＋WSE表面候选</h2><p class="sub">四折各seed42；最多1200个真实表面点，短缺用mask、空池明确拒绝定位。原SigLIP2／Pi3X／GT2D ROI与表面loss不变。训练固定表面子集，不保留离表面扰动；输出同时评价global_mean和argmax。</p>
<div class="stats">__STATUS__</div><div class="footer">状态快照（不是实时监控）：__TIME__。准备5564–5567；训练5568[0–3%2]；汇总5569。四折训练与评价已完成；W5 global_mean 66.07 cm，当前3D最佳仍为W1。</div></header>
<div class="toolbar">__CHIPS__ <button onclick="reset()">显示全部关系</button><span id="selection">点击一个版本，突出它的全部来源。</span></div>
<div class="graph">__SVG__</div>
<p class="footer">历史W3/W4保持停止。U-A0/U-A1/U-A2专指早期Uniform_GT，不是方向A系列。原始标定单位已确认为cm，历史数值不缩放；Kitchen单折与四折平均不能直接排名。本图不把工程缓存重试各算作独立模型。</p>
<p><a class="btn" href="version_graph.svg">打开完整SVG</a> <a class="btn" href="version_history.md">Markdown版本谱系</a> <a class="btn" href="first_principles.md">更新后的第一性原理分析</a> <a class="btn" href="../surface_wse/index.html">表面候选检查</a> <a class="btn" href="../cone_review20/review/index_focus.html">20例方向诊断</a></p></main>
<script>const versions=__DATA__;const byId=Object.fromEntries(versions.map(x=>[x.id,x]));
function reset(){document.querySelectorAll('.muted,.focus').forEach(x=>x.classList.remove('muted','focus'));document.getElementById('selection').textContent='点击一个版本，突出它的全部来源。'}
function select(id){const keep=new Set();function visit(k){if(keep.has(k))return;keep.add(k);byId[k].parent.forEach(visit)}visit(id);document.querySelectorAll('.node').forEach(x=>x.classList.toggle('muted',!keep.has(x.dataset.id)));document.querySelectorAll('.edge').forEach(x=>{const yes=keep.has(x.dataset.parent)&&keep.has(x.dataset.child);x.classList.toggle('muted',!yes);x.classList.toggle('focus',yes)});document.getElementById('selection').textContent=id+' ← '+(byId[id].parent.join('＋')||'起点')+'；显示其全部来源。'}
function jump(id){select(id);document.getElementById('v-'+id).scrollIntoView({behavior:'smooth',block:'center'})}
document.querySelectorAll('.node').forEach(n=>{n.addEventListener('click',()=>select(n.dataset.id));n.addEventListener('keydown',e=>{if(e.key==='Enter')select(n.dataset.id)})});
</script></html>"""
page=page.replace('__MAIN__',buttons).replace('__STATUS__',cards).replace('__TIME__',stamp).replace('__CHIPS__',chips).replace('__SVG__',graphic).replace('__DATA__',json.dumps(NODES,ensure_ascii=False))
(OUT/'index.html').write_text(page)
print('GRAPH_RENDERED',len(NODES),'nodes',W,H,stamp)
