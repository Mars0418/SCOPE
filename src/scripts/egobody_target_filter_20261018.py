#!/usr/bin/env python3
"""Filter the 30 downloaded EgoBody pilot moments; preserve all raw/history data."""
import json, math, hashlib, html, collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
SRC=ROOT/'outputs/egobody_target_review_20261017/cases.json'
OUT=ROOT/'outputs/egobody_target_filter_20261018'
OUT.mkdir(exist_ok=True)
cases=json.loads(SRC.read_text())
selection=json.loads((ROOT/'data/egobody_pilot_20261017/audit/pilot_selection.json').read_text())
scenes={s['recording_name']:s['scene_name'] for s in selection}
records=[]
for c in cases:
    rec=c['recorded_point_master_m']; surf=c['recovered_point_master_m']
    reference=surf if surf is not None else rec
    rays=[]
    for ray in c['perturbation']['rays']:
        p=ray['point_master_m']
        dist=math.dist(p,reference) if p is not None and reference is not None else None
        rays.append({'axis':ray['axis'],'angle_deg':ray['angle_deg'],
                     'distance_to_reference_m':dist,'has_intersection':p is not None,
                     'jump':dist>.1 if dist is not None else None})
    valid=[r for r in rays if r['distance_to_reference_m'] is not None]
    jumps=sum(r['jump'] for r in valid)
    # "More than half of the landing points": denominator = actual measured hits.
    # No intersection is missing evidence, never a numerical displacement or stable hit.
    unstable=bool(valid) and jumps*2>len(valid)
    gap=math.dist(rec,surf) if rec is not None and surf is not None else None
    reasons=[]
    if reference is None: reasons.append('neither_recorded_nor_surface')
    if gap is not None and gap>.1: reasons.append('recorded_surface_gap_gt_0.1m')
    if unstable: reasons.append('majority_perturbed_hits_jump_gt_0.1m')
    category='both' if rec is not None and surf is not None else 'recorded_only' if rec is not None else 'surface_only' if surf is not None else 'neither'
    records.append({'case_id':c['case_id'],'recording':c['recording'],'scene':scenes[c['recording']],
      'action':c['action'],'frame':c['frame'],'category':category,'keep':not reasons,
      'rejection_reasons':reasons,'primary_rejection_reason':reasons[0] if reasons else None,
      'recorded_surface_gap_m':gap,'stability_reference':'surface' if surf is not None else 'recorded' if rec is not None else None,
      'valid_perturbation_hits':len(valid),'missing_perturbation_hits':len(rays)-len(valid),'jump_count':jumps,
      'stability_evidence':'unavailable' if not valid else 'limited' if len(valid)<5 else 'available',
      'perturbation_rays':rays,'review_url':'../egobody_target_review_20261017/'+c['case_page'],
      'verified_target_gt':False})
kept=[r for r in records if r['keep']]
both=[r['recorded_surface_gap_m'] for r in kept if r['category']=='both']
bins=np.linspace(0,.1,6);counts,_=np.histogram(both,bins)
summary={'scope':'downloaded 30-case pilot only; NOT full EgoBody','input_cases':len(records),
 'retained_cases':len(kept),'retained_fraction':len(kept)/len(records),
 'retained_recordings':len(set(r['recording'] for r in kept)),
 'retained_scene_ids':sorted(set(r['scene'] for r in kept)),
 'retained_scene_count':len(set(r['scene'] for r in kept)),
 'retained_categories':dict(collections.Counter(r['category'] for r in kept)),
 'sequential_rejections':dict(collections.Counter(r['primary_rejection_reason'] for r in records if not r['keep'])),
 'stability_unavailable_retained':[r['case_id'] for r in kept if r['stability_evidence']=='unavailable'],
 'stability_limited_retained':[r['case_id'] for r in kept if r['stability_evidence']=='limited'],
 'retained_with_at_least_5_perturbation_hits':sum(r['valid_perturbation_hits']>=5 for r in kept),
 'both_distance_m':{'n':len(both),'mean':float(np.mean(both)),'median':float(np.median(both)),
    'min':float(min(both)),'max':float(max(both))},
 'histogram':{'edges_m':bins.tolist(),'counts':counts.tolist(),'interval_convention':'[left,right), last includes right'},
 'rules':{'agreement_max_m':.1,'perturbation_angles_deg':[-2,-1,1,2],
   'perturbation_axes':2,'jump_threshold_m':.1,'jump_threshold_status':'assumed; not yet explicitly confirmed by user',
   'majority_denominator':'valid perturbed surface hits, strictly greater than half',
   'missing_hits':'not counted as jumps; reported separately; zero hits cannot establish stability',
   'reference':'central surface hit when available; otherwise recorded point',
   'raw_data_deleted':False}}
per=[]
for scene in summary['retained_scene_ids']:
    rows=[r for r in records if r['scene']==scene]; k=[r for r in rows if r['keep']]
    per.append({'scene':scene,'action':k[0]['action'],'input':len(rows),'retained':len(k),
                'categories':dict(collections.Counter(r['category'] for r in k))})
summary['per_scene']=per
for name,data in [('summary.json',summary),('filter_manifest.json',records),('retained_cases.json',kept),
                  ('rejected_cases.json',[r for r in records if not r['keep']])]:
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
labels=['0-2','2-4','4-6','6-8','8-10']
bars=ax.bar(labels,counts,color='#3274a1',width=.72)
ax.bar_label(bars,padding=4);ax.set_ylim(0,max(counts)+1)
ax.set_xlabel('Recorded-to-surface distance (cm)');ax.set_ylabel('Retained moments')
ax.set_title('EgoBody pilot: agreement after filtering (n='+str(len(both))+')')
ax.yaxis.get_major_locator().set_params(integer=True)
fig.savefig(OUT/'agreement_histogram.png',dpi=180);fig.savefig(OUT/'agreement_histogram.svg');plt.close(fig)
def esc(v):return html.escape(str(v))
rows=''
for r in records:
    gap='—' if r['recorded_surface_gap_m'] is None else f"{r['recorded_surface_gap_m']*100:.2f}"
    reasons='；'.join(r['rejection_reasons']) or ('保留；稳定性无法验证' if r['stability_evidence']=='unavailable' else '保留；偏转证据较少' if r['stability_evidence']=='limited' else '保留')
    rows+=f"<tr><td><a href='{esc(r['review_url'])}'>{esc(r['action'])} / {r['frame']}</a></td><td>{esc(r['category'])}</td><td>{gap}</td><td>{r['jump_count']}/{r['valid_perturbation_hits']}</td><td>{r['missing_perturbation_hits']}</td><td>{esc(reasons)}</td></tr>"
scene_rows=''.join(f"<tr><td>{esc(p['scene'])} ({esc(p['action'])})</td><td>{p['input']}</td><td>{p['retained']}</td><td>{p['categories'].get('recorded_only',0)}</td><td>{p['categories'].get('surface_only',0)}</td><td>{p['categories'].get('both',0)}</td></tr>" for p in per)
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EgoBody 落点筛选</title><style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;color:#202b38;background:#fafbfc}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #d5dde5}}img{{max-width:100%;height:auto}}a{{color:#176098}}.scroll{{overflow:auto}}h1,h2{{line-height:1.3}}</style>
<h1>EgoBody 3D 落点筛选：30 时刻先导样本</h1>
<p>3 个场景 ID、3 段录制；保留 <b>20/30</b> 个时刻（66.7%）。仅记录点 2，只有表面点 4，两者都有 14。<b>不是全量 EgoBody 统计。</b></p>
<h2>筛选口径</h2><p>两类点均缺失则剔除；同时存在且距离 &gt;10 cm 则剔除；对两个方向分别偏转 ±1°、±2°，有效落点中超过一半距离参考点 &gt;10 cm 则剔除。跳变阈值 10 cm 为暂定。优先以中央表面点为参考，没有表面点则以记录点为参考。</p>
<p>无交点只表示无法测量，不记作跳变，也不当作稳定。chat/1696 的 8 条偏转射线均无交点：按用户三条规则暂留，但<b>稳定性无法验证</b>；chat/1985 只有 2 条有效落点，证据有限。20 个保留时刻不等于 20 个已经验证可靠的 GT。</p>
<p>顺序剔除：无落点 6；两点不一致 3；多数偏转落点跳变 1。原始文件与旧审查结果均保留。</p>
<h2>按场景统计</h2><div class="scroll"><table><thead><tr><th>场景 ID / 活动</th><th>输入时刻</th><th>保留</th><th>仅记录</th><th>仅表面</th><th>两者都有</th></tr></thead><tbody>{scene_rows}</tbody></table></div>
<h2>保留样本中两类落点的距离差</h2><p>共 {len(both)} 个；均值 {np.mean(both)*100:.2f} cm，中位数 {np.median(both)*100:.2f} cm，范围 {min(both)*100:.2f}–{max(both)*100:.2f} cm。已按 ≤10 cm 筛选，不代表原始总体的一致性分布。</p>
<img src="agreement_histogram.png" alt="筛选后14时刻记录点与表面点距离差，0到10厘米，每2厘米一组">
<h2>逐时刻审计（点击返回多视角审查）</h2><div class="scroll"><table><thead><tr><th>活动 / 帧</th><th>点类型</th><th>距离差 cm</th><th>跳变 / 有效落点</th><th>无交点次数</th><th>结论 / 原因</th></tr></thead><tbody>{rows}</tbody></table></div>
<p><a href="summary.json">统计 JSON</a> · <a href="filter_manifest.json">完整筛选清单</a> · <a href="retained_cases.json">保留清单</a> · <a href="rejected_cases.json">剔除清单</a></p></html>"""
(OUT/'index.html').write_text(page)
assert len({r['case_id'] for r in records})==len(records)==30
assert sum(counts)==len(both)==14
assert len(kept)==20
assert sum(summary['retained_categories'].values())==20
for r in records:
    assert not(r['keep'] and r['recorded_surface_gap_m'] is not None and r['recorded_surface_gap_m']>.1)
    assert r['jump_count']<=r['valid_perturbation_hits']<=8
(OUT/'validation.json').write_text(json.dumps({'assertions_passed':True,'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'source_preserved':True},indent=2)+'\n')
link=ROOT/'outputs/candidate_coverage_review_v1'/OUT.name
if not link.exists():link.symlink_to(OUT,target_is_directory=True)
print(json.dumps(summary,ensure_ascii=False,indent=2))
