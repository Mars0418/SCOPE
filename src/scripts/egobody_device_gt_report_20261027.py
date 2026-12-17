"""Aggregate all original frames; report untruncated gap distributions and missingness."""
from pathlib import Path
import collections,datetime,hashlib,html,importlib.util,json,math,os
import numpy as np
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project');O=R/'outputs/egobody_device_gt_20261027';OLD=R/'outputs/egobody_full_gt_20261021'
spec=importlib.util.spec_from_file_location('device_gt',R/'src/scripts/egobody_device_gt_20261027.py')
gt=importlib.util.module_from_spec(spec);spec.loader.exec_module(gt)
def room(scene):
    for x in ['seminar_d78','seminar_g110','cnb_dlab']:
        if scene.startswith(x):return x
    return scene
BINS=[0,1,2,5,10,20,50,100,float('inf')]
BIN_NAMES=['<1','1–2','2–5','5–10','10–20','20–50','50–100','≥100']
def stats(values):
    a=np.asarray(values,float)*100
    if not len(a):return dict(n=0)
    h,_=np.histogram(a,bins=BINS)
    return dict(n=len(a),mean_cm=float(a.mean()),std_cm=float(a.std()),
        quantiles_cm={str(q):float(np.quantile(a,q/100)) for q in [0,1,5,25,50,75,90,95,99,100]},
        strict_below={str(t):dict(count=int((a<t).sum()),percent=float((a<t).mean()*100)) for t in [1,2,5,10,20,50,100]},
        bins=[dict(interval_cm=n,count=int(c),percent=float(100*c/len(a))) for n,c in zip(BIN_NAMES,h)])
def main():
    protocol=gt.verify_protocol();jobs=json.loads((O/'recordings.json').read_text())
    missing=[j['recording'] for j in jobs if not (O/'recordings'/j['recording']/'complete.json').exists()]
    if missing:
        gt.save(O/'aggregation_pending.json',dict(missing=missing,completed=len(jobs)-len(missing)));raise RuntimeError(str(len(missing))+' recordings incomplete')
    scopes={name:dict(frames=0,categories=collections.Counter(),missing_inputs=collections.Counter(),gaps=[],
                both_lt10=0,both_lt10_and_prior_stability=0,signed=[]) for name in ['all','no_h52']}
    scenes=collections.defaultdict(lambda:dict(frames=0,categories=collections.Counter(),gaps=[]))
    rooms=collections.defaultdict(lambda:dict(frames=0,categories=collections.Counter(),gaps=[]))
    old={}
    with (OLD/'all_frames_audit.jsonl').open() as f:
        for line in f:
            x=json.loads(line);old[x['case_id']]={k:x.get(k) for k in ['recorded_surface_gap_m','keep','eye_master_m','ray_unit_master','recorded_distance_m','recorded_point_master_m','gaze_timestamp_100ns']}
    old_gaps=[x['recorded_surface_gap_m'] for x in old.values() if x['recorded_surface_gap_m'] is not None]
    comparison=collections.Counter();common_new=[];common_old=[];max_shift_residual=0.;checked_ray=checked_recorded=0
    paths={name:O/(name+'.tmp') for name in ['all_frames.jsonl','both_points.jsonl','both_points_gap_lt10cm.jsonl']}
    files={k:p.open('w') for k,p in paths.items()};seen=set();ph=gt.digest(O/'protocol.json')
    try:
        for job in jobs:
            dest=O/'recordings'/job['recording'];done=json.loads((dest/'complete.json').read_text())
            assert done['protocol_sha256']==ph and done['audit_sha256']==gt.digest(dest/'audit.jsonl')
            frames=set()
            for line in (dest/'audit.jsonl').open():
                x=json.loads(line);sid=x['case_id'];assert sid not in seen;seen.add(sid);frames.add(x['frame'])
                assert x['protocol_version']==gt.POLICY['version'];files['all_frames.jsonl'].write(line)
                scene=x['scene'];category=x.get('category','missing_input');gap=x.get('recorded_surface_gap_m')
                sc=[scopes['all']]+([scopes['no_h52']] if room(scene)!='seminar_h52' else [])
                for s in sc:
                    s['frames']+=1;s['categories'][category]+=1
                    if category=='missing_input':s['missing_inputs'][x['primary_rejection_reason']]+=1
                    if gap is not None:
                        s['gaps'].append(gap);s['signed'].append(x['recorded_distance_m']-x['recovered_distance_m'])
                        s['both_lt10']+=int(gap<.1);s['both_lt10_and_prior_stability']+=int(gap<.1 and x['keep'])
                for group in [scenes[scene],rooms[room(scene)]]:
                    group['frames']+=1;group['categories'][category]+=1
                    if gap is not None:group['gaps'].append(gap)
                if category=='both':
                    assert gap is not None and math.isfinite(gap) and gap>=0
                    files['both_points.jsonl'].write(line)
                    if gap<.1:files['both_points_gap_lt10cm.jsonl'].write(line)
                prev=old[sid];og=prev['recorded_surface_gap_m']
                if gap is not None and og is not None:
                    comparison['both_in_old_and_new']+=1
                    comparison[('old_lt10' if og<.1 else 'old_ge10')+'__'+('new_lt10' if gap<.1 else 'new_ge10')]+=1
                    common_new.append(gap);common_old.append(og)
                elif gap is not None:comparison['newly_has_both']+=1
                elif og is not None:comparison['lost_both']+=1
                if x.get('eye_source') and prev['ray_unit_master'] is not None:
                    assert x['gaze_timestamp_100ns']==prev['gaze_timestamp_100ns']
                    assert np.allclose(x['ray_unit_master'],prev['ray_unit_master'],rtol=0,atol=1e-9);checked_ray+=1
                    if x['recorded_point_master_m'] is not None and prev['recorded_point_master_m'] is not None:
                        expected=np.array(prev['recorded_point_master_m'])+np.array(x['eye_master_m'])-np.array(prev['eye_master_m'])
                        residual=float(np.linalg.norm(np.array(x['recorded_point_master_m'])-expected))
                        assert residual<1e-6;max_shift_residual=max(max_shift_residual,residual);checked_recorded+=1
            assert frames==set(range(job['first'],job['last']+1))
    finally:
        for f in files.values():f.close()
    assert len(seen)==protocol['official_frames']==len(old)==219731
    for name,p in paths.items():p.replace(O/name)
    result=dict(status='complete',unit='cm',official_frames=len(seen),recordings=len(jobs),scenes=len(scenes),rooms=len(rooms),
        source='same-time measured Kinect depth surface, new device-head eye proxy, unchanged official gaze direction and recorded distance',
        noise='none',training_split=None,distribution_prefilter='none beyond data availability and valid new device ray; gap/stability thresholds NOT applied before statistics',
        scopes={},per_scene={},per_room={},old_full_unfiltered_gap=stats(old_gaps),
        common_pairs=dict(counts=dict(comparison),new=stats(common_new),old=stats(common_old)),
        verification=dict(unique_original_frame_coverage=True,matching_original_ray_and_timestamp=checked_ray,
            recorded_point_shift_identity_checked=checked_recorded,max_recorded_shift_residual_m=max_shift_residual,
            pilot_status=json.loads((O/'pilot.json').read_text())['status']),
        protocol_sha256=ph,completed_utc=gt.now())
    for name,s in scopes.items():
        result['scopes'][name]={k:dict(v) if isinstance(v,collections.Counter) else v for k,v in s.items() if k not in ['gaps','signed']}
        result['scopes'][name]['gap']=stats(s['gaps'])
        result['scopes'][name]['signed_recorded_minus_surface_cm']={str(q):float(np.quantile(np.asarray(s['signed'])*100,q/100)) for q in [5,50,95]}
    for dest,groups in [('per_scene',scenes),('per_room',rooms)]:
        for name,s in sorted(groups.items()):result[dest][name]=dict(frames=s['frames'],categories=dict(s['categories']),gap=stats(s['gaps']))
    gt.save(O/'summary.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(a,b)=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    x=np.arange(len(BIN_NAMES));w=.38
    for j,(name,label,color) in enumerate([('all','All original scenes','#1b6ca8'),('no_h52','Excluding seminar_h52','#d88921')]):
        vals=result['scopes'][name]['gap']['bins'];a.bar(x+(j-.5)*w,[v['percent'] for v in vals],w,label=label,color=color)
    a.set(xticks=x,xticklabels=BIN_NAMES,xlabel='Recorded-to-surface gap (cm)',ylabel='Share of valid pairs (%)',title='New device-eye GT: unfiltered gap distribution');a.legend(fontsize=9)
    for arr,label,color in [(common_new,'New device origin (same pairs)','#1b6ca8'),(common_old,'Old gaze origin (same pairs)','#999999')]:
        values=np.sort(np.asarray(arr)*100);b.plot(np.maximum(values,1e-4),np.arange(1,len(values)+1)/len(values)*100,label=label,color=color,lw=1.8)
    b.axvline(10,color='#d44',ls='--',lw=1,label='10 cm reference');b.set_xscale('log')
    b.set(xlim=(.01,1000),ylim=(0,100),xlabel='Recorded-to-surface gap (cm, log scale)',ylabel='Cumulative share (%)',title='Paired old/new comparison; no threshold prefilter')
    b.grid(alpha=.2);b.legend(fontsize=8,loc='lower right')
    fig.savefig(O/'gap_distribution.png',dpi=180);plt.close(fig)
    lines=['# 新设备眼点 GT：记录点与表面交点距离差','',
        '全部125段录制、219,731个官方帧号。统计在10cm及稳定性筛选之前进行；两点缺失样本单列。N025已关闭，新训练划分尚未生成。','',
        '记录点 = 新设备眼点 + 原单位gaze方向 × 原记录距离；表面点 = 从同一新眼点、同一原方向与同步实测Kinect深度三角面最近求交。','',
        '| 统计范围 | 总帧数 | 两点都有 | 中位数 cm | 均值 cm | P90 cm | P95 cm | P99 cm | <10cm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,label in [('all','全部场景'),('no_h52','排除 seminar_h52')]:
        s=result['scopes'][name];g=s['gap'];q=g['quantiles_cm'];t=g['strict_below']['10']
        lines.append(f"| {label} | {s['frames']:,} | {g['n']:,} | {q['50']:.3f} | {g['mean_cm']:.3f} | {q['90']:.3f} | {q['95']:.3f} | {q['99']:.3f} | {t['count']:,} ({t['percent']:.2f}%) |")
    lines+=['','## 距离差分布','', '| 区间 cm（左闭右开） | 全部场景数量 | 占两点都有比例 | 排除h52数量 | 占两点都有比例 |','|---|---:|---:|---:|---:|']
    for a,b in zip(result['scopes']['all']['gap']['bins'],result['scopes']['no_h52']['gap']['bins']):
        lines.append(f"| {a['interval_cm']} | {a['count']:,} | {a['percent']:.2f}% | {b['count']:,} | {b['percent']:.2f}% |")
    lines+=['','## 缺失类别','']
    for name,label in [('all','全部'),('no_h52','排除h52')]:
        s=result['scopes'][name];lines+=[f"- {label}：{s['categories']}；缺输入原因：{s['missing_inputs']}。"]
    lines+=['','## 分房间','', '| 房间 | 两点都有 | 中位数 cm | P90 cm | <10cm 比例 |','|---|---:|---:|---:|---:|']
    for name,s in result['per_room'].items():
        g=s['gap'];lines.append(f"| {name} | {g['n']:,} | {g['quantiles_cm']['50']:.3f} | {g['quantiles_cm']['90']:.3f} | {g['strict_below']['10']['percent']:.2f}% |")
    lines+=['','## 与旧眼点对照','',f"相同且新旧两点都存在的样本：{dict(comparison)}。",
        '上述阈值翻转只以两点距离差判断，没有叠加旧稳定性筛选。完整分位数、15个场景ID统计及原始样本覆盖校验见 summary.json。',
        '', 'both_points_gap_lt10cm.jsonl 仅为新阈值诊断子集；没有生成 train/val/test 划分，不能把原官方 split 字段误作新训练划分。',
        '旧眼点的GT、旧训练及全部原始数据保留；新结果未进行逐例人工复核。设备头部位置按用户要求作为眼点代理。']
    (O/'report.md').write_text('\n'.join(lines)+'\n')
    rows=[]
    for name,label in [('all','全部场景'),('no_h52','排除 seminar_h52')]:
        s=result['scopes'][name];g=s['gap'];rows.append(f"<tr><td>{label}</td><td>{s['frames']:,}</td><td>{g['n']:,}</td><td>{g['quantiles_cm']['50']:.2f}</td><td>{g['mean_cm']:.2f}</td><td>{g['strict_below']['10']['percent']:.2f}%</td></tr>")
    binrows=[]
    for a,b in zip(result['scopes']['all']['gap']['bins'],result['scopes']['no_h52']['gap']['bins']):
        binrows.append(f"<tr><td>{a['interval_cm']}</td><td>{a['count']:,}</td><td>{a['percent']:.2f}%</td><td>{b['count']:,}</td><td>{b['percent']:.2f}%</td></tr>")
    roomrows=[]
    for name,v in result['per_room'].items():
        g=v['gap'];roomrows.append(f"<tr><td>{html.escape(name)}</td><td>{g['n']:,}</td><td>{g['quantiles_cm']['50']:.2f}</td><td>{g['quantiles_cm']['90']:.2f}</td><td>{g['strict_below']['10']['percent']:.2f}%</td></tr>")
    missingrows=[]
    labels={'both':'两点都有','recorded_only':'只有记录点','surface_only':'只有表面点','neither':'两点都没有','missing_input':'缺输入或无效射线／设备位姿'}
    for key,label in labels.items():
        missingrows.append(f"<tr><td>{label}</td><td>{result['scopes']['all']['categories'].get(key,0):,}</td><td>{result['scopes']['no_h52']['categories'].get(key,0):,}</td></tr>")
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EgoBody 新设备眼点 GT 距离差分布</title>
<style>
body{font:16px/1.65 system-ui,-apple-system,sans-serif;max-width:1250px;margin:32px auto;padding:0 24px 60px;color:#202b3b;background:#fafbfc}
h1{font-size:29px;line-height:1.3;margin-bottom:10px}h2{font-size:21px;margin-top:0}.muted{color:#617083}.tag{color:#145c87;background:#e8f2f8;border-radius:6px;padding:4px 10px;font-size:13px}
section{background:white;border:1px solid #dfe5eb;border-radius:10px;padding:24px;margin:20px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:10px 14px;border-bottom:1px solid #e6eaf0;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#f3f6f9}tr:last-child td{border:0}
img{display:block;max-width:100%;height:auto}a{color:#1267a4}code{background:#eef2f6;padding:2px 6px}pre{white-space:pre-wrap;font:14px/1.65 ui-monospace,monospace}
</style><h1>EgoBody：新设备眼点 GT 距离差分布</h1><p class="muted">全部 125 段录制 · 219,731 个官方帧号 · 全量重新求交</p>
<p><span class="tag">N025 已关闭</span> <span class="tag">新划分尚未生成</span> <span class="tag">无训练任务</span></p>
<section><h2>统计口径</h2><p>记录点 = 新设备眼点 + 原单位 gaze 方向 × 原记录距离。表面点从同一新眼点、沿同一原方向，与同步实测 Kinect 深度三角面重新求最近交点。</p>
<p><strong>距离差是两点之间的欧氏距离。比例的分母是“两点都有”的样本；没有先应用 10 cm 或稳定性筛选。</strong>设备头部位置按本轮要求作为眼点代理。</p>
<table><tr><th>范围</th><th>总帧数</th><th>两点都有</th><th>中位数 cm</th><th>均值 cm</th><th>&lt;10 cm</th></tr>"""+''.join(rows)+"""</table>
<p><a href="summary.json">完整统计 JSON</a> · <a href="report.md">报告 Markdown</a> · <a href="gap_distribution.png">打开大图</a></p></section>
<section><h2>完整距离差分布与新旧眼点对照</h2><img src="gap_distribution.png" alt="距离差区间占比与相同样本的新旧眼点累计分布">
<p class="muted">右图仅比较新旧两点均存在的同一批样本；红线为 10 cm 参考线。该图用于比较两种点的一致性，不代表独立人工标注误差。</p></section>
<section><h2>距离差区间</h2><p class="muted">单位 cm；区间左闭右开，严格小于 10 cm 不包含等于 10 cm。</p>
<table><tr><th>区间 cm</th><th>全部场景数量</th><th>比例</th><th>排除 h52 数量</th><th>比例</th></tr>"""+''.join(binrows)+"""</table></section>
<section><h2>缺失情况</h2><table><tr><th>类别</th><th>全部场景</th><th>排除 h52</th></tr>"""+''.join(missingrows)+"""</table></section>
<section><h2>分房间统计</h2><p class="muted">同名房间的日期版本合并；15 个原始场景 ID 的单独统计见 JSON。</p><table><tr><th>房间</th><th>两点都有</th><th>中位数 cm</th><th>P90 cm</th><th>&lt;10 cm</th></tr>"""+''.join(roomrows)+"""</table></section>
<section><details><summary>查看完整文字报告、分位数与校验说明</summary><pre>"""+html.escape('\n'.join(lines))+"""</pre></details></section></html>"""
    (O/'index.html').write_text(page)
    gt.save(O/'completed.json',dict(status='complete',frames=len(seen),summary_sha256=gt.digest(O/'summary.json'),
        report_source_sha256=gt.digest(Path(__file__)),outputs={n:gt.digest(O/n) for n in ['all_frames.jsonl','both_points.jsonl','both_points_gap_lt10cm.jsonl']},completed_utc=gt.now()))
    print('AGGREGATE_COMPLETE',json.dumps({k:result[k] for k in ['official_frames','scopes','common_pairs','verification']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
