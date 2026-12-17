"""Render the local Markdown report with a small dependency-free, task-scoped formatter."""
from pathlib import Path
import re,html
R=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
D=R/"outputs/W1_W5_geometry_diagnostic_v1"
def inline(s):
    s=html.escape(s)
    s=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",s)
    s=re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",r'<figure><a href="\2" target="_blank"><img src="\2" alt="\1"></a><figcaption>\1 · 点击查看大图；同名SVG可用于论文排版</figcaption></figure>',s)
    s=re.sub(r"\[([^\]]+)\]\(([^)]+)\)",r'<a href="\2">\1</a>',s)
    return s
lines=(D/"report.md").read_text().splitlines();body=[];nav=[];i=0;section=0
while i<len(lines):
    s=lines[i]
    if not s.strip():i+=1;continue
    if s.startswith("#"):
        n=len(s)-len(s.lstrip("#"));title=s[n:].strip()
        if n==2:
            section+=1;nav.append(f'<a href="#s{section}">{html.escape(title)}</a>')
        anchor=f' id="s{section}"' if n==2 else ""
        body.append(f'<h{n}{anchor}>{inline(title)}</h{n}>');i+=1
    elif s.startswith("    "):
        chunks=[]
        while i<len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
            chunks.append(lines[i][4:] if lines[i].startswith("    ") else "");i+=1
        body.append("<pre>"+html.escape("\n".join(chunks).rstrip())+"</pre>")
    elif s.startswith("|"):
        table=[]
        while i<len(lines) and lines[i].startswith("|"):
            cells=[x.strip() for x in lines[i].strip().strip("|").split("|")];i+=1
            if all(re.fullmatch(r"[: -]+",x) for x in cells):continue
            tag="th" if not table else "td"
            table.append("<tr>"+"".join(f"<{tag}>{inline(x)}</{tag}>" for x in cells)+"</tr>")
        body.append('<div class="table"><table>'+"".join(table)+"</table></div>")
    elif s.startswith("- ") or re.match(r"^\d+\. ",s):
        ordered=not s.startswith("- ");tag="ol" if ordered else "ul";items=[]
        while i<len(lines) and (bool(re.match(r"^\d+\. ",lines[i])) if ordered else lines[i].startswith("- ")):
            text=re.sub(r"^\d+\. ","",lines[i]) if ordered else lines[i][2:]
            items.append("<li>"+inline(text)+"</li>");i+=1
        body.append("<"+tag+">"+"".join(items)+"</"+tag+">")
    elif s.startswith("!["):
        body.append(inline(s));i+=1
    else:
        body.append("<p>"+inline(s)+"</p>");i+=1
page='''<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>W1 / W5 几何诊断与论文规划</title><style>
:root{color-scheme:light}body{font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif;color:#233348;background:#f3f6fa;margin:0}
main{max-width:1180px;background:white;margin:24px auto;padding:32px 42px;border:1px solid #dce4ee;border-radius:14px}
h1{font-size:30px;line-height:1.3}h2{font-size:24px;margin-top:46px;border-top:1px solid #dce4ee;padding-top:24px;scroll-margin-top:20px}h3{font-size:19px;margin-top:28px}
a{color:#2364a8}nav{display:flex;gap:10px 20px;flex-wrap:wrap;background:#eaf0f7;padding:16px;border-radius:8px}
.table{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:15px}td,th{text-align:left;padding:10px;border-bottom:1px solid #dce4ee}th{background:#eef3f9}
pre{background:#142439;color:#e5edf7;overflow-x:auto;border-radius:9px;padding:18px;line-height:1.65;font-size:14px}
figure{margin:22px 0;background:#fff;border:1px solid #dce4ee;padding:10px;border-radius:10px}img{width:100%;height:auto}figcaption{font-size:13px;color:#63738b;text-align:center}
li{margin:8px 0}.files{font-size:14px;color:#63738b}strong{color:#142e4b}
@media(max-width:700px){main{margin:0;padding:18px;border:0}h1{font-size:25px}body{font-size:15px}}
</style></head><body><main>'''
page+='<nav>'+"".join(nav)+'</nav>'+"".join(body)
page+='<p class="files"><a href="report.md">Markdown报告</a> · <a href="summary.json">汇总和核验记录</a> · <a href="records.jsonl">逐样本诊断</a></p></main></body></html>'
(D/"index.html").write_text(page,encoding="utf8")
link=R/"outputs/candidate_coverage_review_v1/w1_w5_diagnostic"
if link.is_symlink():assert link.resolve()==D.resolve()
else:assert not link.exists();link.symlink_to(D,target_is_directory=True)
# Every referenced local plot must exist; no remote assets/CDNs.
for s in re.findall(r'<img src="([^"]+)"',page):
    assert (D/s).is_file() and (D/s).stat().st_size>1000
print("REPORT_READY",len(page),D/"index.html")

