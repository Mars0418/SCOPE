"""Render the report Markdown using only the Python standard library."""
from pathlib import Path
import html,re,json,datetime,hashlib
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
DOC=ROOT/'src/docs/阶段汇报_多视角3D注视目标预测_2026-10-14.md'
OUT=ROOT/'outputs/progress_report_20261014'
def inline(s):
    s=html.escape(s)
    s=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',lambda m:'<a href="'+m[2]+'">'+m[1]+'</a>',s)
    s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s)
    s=re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',s)
    return s
text=DOC.read_text();lines=text.splitlines();parts=[];toc=[];i=0;section=0
while i<len(lines):
    l=lines[i].strip()
    if not l:i+=1;continue
    if l.startswith('#'):
        level=len(l)-len(l.lstrip('#'));title=l[level:].strip()
        ident=''
        if level==2:
            section+=1;ident='section-'+str(section);toc.append((ident,title))
        parts.append('<h'+str(level)+((' id="'+ident+'"') if ident else '')+'>'+inline(title)+'</h'+str(level)+'>')
        i+=1;continue
    if l.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',c) for c in cells):rows.append(cells)
            i+=1
        assert rows and all(len(r)==len(rows[0]) for r in rows)
        parts.append('<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+inline(c)+'</th>' for c in rows[0])+'</tr></thead><tbody>')
        for row in rows[1:]:parts.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in row)+'</tr>')
        parts.append('</tbody></table></div>');continue
    if l.startswith('- '):
        parts.append('<ul>')
        while i<len(lines) and lines[i].strip().startswith('- '):
            parts.append('<li>'+inline(lines[i].strip()[2:])+'</li>');i+=1
        parts.append('</ul>');continue
    para=[]
    while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(('#','|','- ')):
        para.append(lines[i].strip());i+=1
    parts.append('<p>'+inline(' '.join(para))+'</p>')
OUT.mkdir(parents=True,exist_ok=True)
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
states=[]
for fold in ['Commons','Kitchen','Lab','Shop']:
    p=ROOT/'outputs/W5_surface_wse_s2_v1'/fold/'seed42/W5'
    d=json.loads((p/'run.json').read_text()) if (p/'run.json').exists() else {}
    label='评价完成' if (p/'evaluation/metrics.json').exists() else ('训练完成、待评价' if d.get('status')=='complete' else ('第'+str(d['epoch'])+'轮' if 'epoch' in d else '等待训练'))
    states.append({'fold':fold,'state':label})
snapshot='；'.join(v['fold']+' '+v['state'] for v in states)
nav=''.join('<a href="#'+ident+'">'+inline(title)+'</a>' for ident,title in toc)
page='''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>阶段汇报 · 多视角3D注视目标预测</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#243b4b;font-family:system-ui,"Microsoft YaHei",sans-serif;font-size:16px;line-height:1.8}header{max-width:1180px;margin:28px auto 0;padding:0 30px;color:#457c94;font-size:13px;letter-spacing:1px}main{max-width:1180px;margin:15px auto 36px;background:white;padding:38px 48px;border:1px solid #dce5ee;border-radius:14px}h1{font-size:29px;line-height:1.5;margin:0 0 18px;color:#15394b}h2{font-size:24px;margin:40px 0 18px;border-bottom:2px solid #bcd9e4;padding-bottom:10px;color:#145c77;scroll-margin-top:90px}h3{font-size:18px;margin:24px 0 10px;color:#1e5265}p{margin:12px 0}strong{font-weight:650;color:#183d50}a{color:#087d9c;text-underline-offset:3px}ul{padding-left:24px;margin:13px 0}li{margin:8px 0}.table-scroll{overflow-x:auto;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.7}th,td{padding:11px 12px;text-align:left;border-bottom:1px solid #e1e9ef;vertical-align:top}th{background:#eef5f8;color:#17475d;font-weight:650;white-space:nowrap}tr:nth-child(even) td{background:#fafcfd}code{font-family:Consolas,monospace;background:#f0f4f7;padding:2px 5px;border-radius:4px;font-size:13px;overflow-wrap:anywhere}.topbar{position:sticky;top:0;z-index:5;background:#f4f7faf5;border-bottom:1px solid #dde6ec;backdrop-filter:blur(8px)}nav{max-width:1180px;margin:auto;padding:12px 30px;display:flex;gap:14px;flex-wrap:wrap;font-size:13px}nav a{text-decoration:none}aside{font-size:13px;line-height:1.7;background:#fff9ee;border-left:3px solid #dbaa50;padding:12px 16px;margin:16px 0 24px}.actions{display:flex;gap:15px;font-size:14px;flex-wrap:wrap}.actions a{border:1px solid #c2d7e1;padding:6px 12px;border-radius:7px;text-decoration:none}.note{font-size:12px;color:#648092;margin-top:12px}@media(max-width:800px){main{padding:22px;margin:12px}h1{font-size:24px}h2{font-size:21px}nav{padding:10px 18px;gap:10px}body{font-size:15px}}@media print{.topbar,.actions,.note,aside,header{display:none}body{background:white;font-size:11pt}main{max-width:none;border:0;margin:0;padding:0}h1{font-size:20pt}h2{font-size:16pt;break-after:avoid}h3{break-after:avoid}table{font-size:9pt}tr{break-inside:avoid}a{color:inherit;text-decoration:none}p,li{orphans:2;widows:2}}
</style></head><body><header>3DCVGTE · RESEARCH PROGRESS · 2026-10-14</header><div class="topbar"><nav>__NAV__</nav></div><main>
<div class="actions"><a href="report.md">Markdown原稿</a><a href="../version_history/index.html">完整版本图</a><a href="../surface_wse/index.html">表面采样审查</a></div>
<aside><b>W5状态快照：</b>__STATUS__。<br>抓取时间：__TIME__；这是静态汇报，不是实时监控。W5四折已完成；当前3D最佳仍为W1。</aside>
__CONTENT__
<div class="note">文件源：__PATH__<br>本页由同一Markdown原稿生成；正文与版本图、训练文件均保存在服务器。</div>
</main></body></html>'''
page=page.replace('__NAV__',nav).replace('__STATUS__',html.escape(snapshot)).replace('__TIME__',stamp).replace('__CONTENT__','\n'.join(parts)).replace('__PATH__',html.escape(str(DOC)))
(OUT/'index.html').write_text(page)
target=OUT/'report.md'
if not target.exists():target.symlink_to(DOC)
assert target.resolve()==DOC.resolve()
public=ROOT/'outputs/candidate_coverage_review_v1/progress_report_20261014'
if not public.exists():public.symlink_to(OUT,target_is_directory=True)
assert public.resolve()==OUT.resolve()
(OUT/'render_metadata.json').write_text(json.dumps({'generated_at_utc':stamp,'source':str(DOC),'source_sha256':hashlib.sha256(DOC.read_bytes()).hexdigest(),'sections':[t for _,t in toc],'W5_snapshot':states},ensure_ascii=False,indent=2))
assert section==6
print('REPORT_RENDERED',DOC,OUT/'index.html',snapshot)
