
"""Finalize measured GT-only results, without additional model runs."""
import sys,json
from pathlib import Path
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
from cvgte.surface_experiment import path
from cvgte.training import atomic_json
def main():
    directory=path(False);evaluation=directory/'evaluation'
    m=json.loads((evaluation/'metrics.json').read_text())
    coverage=json.loads((directory/'coverage.json').read_text())
    protocol=json.loads((directory/'protocol.json').read_text())
    U,M=m['metrics']['uniform'],m['metrics']['surface_mixed']
    def number(x):return '未定义' if x is None else f'{x:.6f}'
    table=[]
    for title,a,b in [
        ('3D距离均值（原标定数值单位）',U['distance_3d']['mean'],M['distance_3d']['mean']),
        ('3D距离中位数',U['distance_3d']['median'],M['distance_3d']['median']),
        ('3D距离P95',U['distance_3d']['p95'],M['distance_3d']['p95']),
        ('2D归一化距离均值',U['distance_2d_normalized']['mean'],M['distance_2d_normalized']['mean']),
        ('角度均值（度）',U['angle_degrees_using_evaluation_gt_eye']['mean'],M['angle_degrees_using_evaluation_gt_eye']['mean']),
        ('in/out AP（越高越好）',U['inout_ap'],M['inout_ap'])]:
        table.append(f'| {title} | {number(a)} | {number(b)} |')
    a,b=U['distance_3d']['mean'],M['distance_3d']['mean']
    if a is None or b is None:verdict='本次无法计算三维GT指标。'
    elif b<a:verdict='本次测试混合采样的平均三维误差更低，但尚非多seed/四折结论。'
    else:verdict='本次混合采样未降低平均三维误差；保留负结果，不据测试GT重新调参。'
    paragraphs=[
        '# GT-only：Pi3X表面引导采样实验交付',
        '## 结论',verdict,
        '两组均仅用真实2D gaze与in/out标注计算10×KL+BCE，3D GT及发布眼点GT仅作评价。不是伪标签对照。',
        '## 测试结果','| 指标 | 均匀采样 | 表面混合采样 |\n| --- | ---: | ---: |\n'+'\n'.join(table),
        '## 实验协议','训练/验证/测试数量：'+json.dumps(protocol['counts'],ensure_ascii=False),
        '固定Pi3X、相同初始化、DINO特征、眼点与GaT方向、场景划分、训练预算。25射线×48点=1200候选；混合每射线34表面附近＋14均匀点，无表面则回退。训练抖动，验证/测试固定。',
        'Pi3X六视角联合建图，原生点图全局Sim3对齐，官方相机z-buffer深度，不补洞。搜索远端为眼点到原生有效表面P95。未使用SAM3。',
        '采样位置不同会改变GT候选分布，不能直接比较loss大小作为准确率。单Kitchen holdout、seed42；未验证物理单位，不能把原数值标为米或厘米。',
        '## 候选覆盖诊断','    '+json.dumps(coverage,ensure_ascii=False,indent=2).replace('\n','\n    '),
        '## 成对3D差值','混合−均匀，负值更好。按样本bootstrap仅作探索；录制序列帧相关，不是独立被试统计证据。',
        '    '+json.dumps(m['paired_3d_difference'],ensure_ascii=False,indent=2).replace('\n','\n    '),
        '## 可视化与文件',
        '- [六视角预测对照](evaluation/index.html)：GT黄色、均匀青色、混合品红，含best/median/worst与最大改善/退化。\n- [四场景候选点分布](coverage_gallery/index.html)。\n- [指标](evaluation/metrics.json)、[逐时刻覆盖](coverage_details.jsonl)、[协议](protocol.json)。',
        'uniform/和surface_mixed/含best.pt、last.pt、history.json、run.json。所有结果仅在服务器，旧v2不覆盖；此轮不包含放宽RetinaFace规则的消融。',
        '## 后续判断',
        '若候选离GT更远，先排查表面缺失、方向偏差和聚簇；若候选更近但预测无提升，检查目标分布和概率加权输出。当前输出仍是候选概率加权平均，可能落在两个表面之间，本轮没有同时修改输出头。后续参数须在验证集确定。']
    text='\n\n'.join(paragraphs)+'\n'
    (directory/'实验交付.md').write_text(text)
    import markdown
    body=markdown.markdown(text,extensions=['tables','fenced_code'])
    css='body{font:16px/1.8 system-ui;max-width:1050px;margin:30px auto;padding:20px;background:#111924;color:#dde7f2}a{color:#88cdff}table{border-collapse:collapse;width:100%}td,th{border:1px solid #44566c;padding:8px}pre{white-space:pre-wrap;background:#203044;padding:15px}'
    (directory/'report.html').write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GT-only表面采样交付</title><style>'+css+'</style>'+body)
    atomic_json(directory/'completion.json',dict(status='complete',GT_only=True,result_verdict=verdict,metrics_path=str(evaluation/'metrics.json')))
    print('FULL_DELIVERY_COMPLETE',verdict,flush=True)
if __name__=='__main__':main()
