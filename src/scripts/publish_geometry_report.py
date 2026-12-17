
"""Publish a Markdown analysis report and a read-only HTML preview, on server only."""
import html,re,json,sys
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
OUT=ROOT/'outputs/geometry_compare_4scenes/analysis'
def main():
    src=ROOT/'src/docs/Pi3X_建图分析与表面引导采样.md'
    text=src.read_text()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'Pi3X_建图分析与表面引导采样.md').write_text(text)
    # Existing Markdown package, if available, handles tables and fenced code.
    try:
        import markdown
        body=markdown.markdown(text,extensions=['tables','fenced_code'])
    except ImportError:
        body='<pre>'+html.escape(text)+'</pre>'
    css='body{max-width:1080px;margin:32px auto;padding:0 22px;font:16px/1.8 system-ui,sans-serif;background:#111924;color:#dde7f2}a{color:#83caff}h1,h2,h3{line-height:1.4}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #415269;padding:8px}th{background:#203044}img{max-width:100%;display:block;margin:16px auto}blockquote{border-left:4px solid #72b7d4;background:#1d3041;padding:10px 18px;margin:18px 0}pre{white-space:pre-wrap;background:#203044;padding:16px;border-radius:8px}code{font-size:14px}section{overflow-x:auto}'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pi3X建图分析与表面引导采样</title><style>'+css+'</style><p><a href="../review/index.html">返回点云审阅</a> · <a href="Pi3X_建图分析与表面引导采样.md">Markdown原文</a></p><section>'+body+'</section></html>'
    (OUT/'report.html').write_text(page)
    # Evidence artifact existence check, not a new model run.
    expected=['comparison_native.jpg','comparison_consistent.jpg','diagnostics.png','calibration_audit.json']
    assert all((OUT/n).is_file() for n in expected)
    print('REPORT_READY',OUT/'report.html',flush=True)
if __name__=='__main__':main()
