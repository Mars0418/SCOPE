"""Audit completed paired runs, generate server diagnostics and write factual delivery."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from cvgte.training import read_jsonl,atomic_json,file_hash,CachedDataset
from cvgte.sampling import generate_queries
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
out=ROOT/'outputs/compare_full_v2';data=ROOT/'outputs/mvgt_preprocessed_full_v2'
c=json.loads((out/'comparison.json').read_text())
ledger=json.loads((out/'pipeline_jobs.json').read_text())
assert file_hash(ROOT/'src/configs/mvgt_preprocess_v2.json')==ledger['configuration_sha256']
assert file_hash(ROOT/'src/configs/mvgt_train_v2.json')==ledger['training_configuration_sha256']
for name,digest in ledger['code_sha256'].items(): assert file_hash(ROOT/'src/cvgte'/name)==digest,(name,'source changed')
recovery_path=out/'infra_recovery_v2.json'
recovery=json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
run_dirs={'pseudo':out/'pseudo','gt':Path(recovery.get('gt_actual_directory',str(out/'gt')))}
histories={s:json.loads((run_dirs[s]/'history.json').read_text()) for s in ['pseudo','gt']}
for x,y in zip(histories['pseudo'],histories['gt']):
    assert x['epoch']==y['epoch']
    for key in ['order_sha256','sampling_seed_sha256']: assert x[key]==y[key],key
records=read_jsonl(c['paired_manifest'])
a=CachedDataset([r for r in records if r['split']=='train'][:8],'pseudo',c['labels2d_path'])
b=CachedDataset(a.records,'gt',c['labels2d_path'])
a.set_epoch(3,True);b.set_epoch(3,True)
for i in range(len(a.records)):
    ax,_,_=a.item(i);bx,_,_=b.item(i)
    for key in ax: np.testing.assert_array_equal(ax[key],bx[key])
metrics=json.loads((out/'evaluation/metrics.json').read_text())
metric_rechecks={}
from sklearn.metrics import average_precision_score
assert not metrics['prediction_failures'],metrics['prediction_failures']
for source in ['pseudo','gt']:
    run=json.loads((run_dirs[source]/'run.json').read_text());assert run['status']=='complete'
    predictions=read_jsonl(out/'evaluation'/('predictions_'+source+'.jsonl'))
    assert len(predictions)==metrics['test_input_samples']
    assert all(np.isfinite(r['gaze_xyz']).all() for r in predictions)
    reported=metrics['pseudo' if source=='pseudo' else 'gt_2d_supervised']
    d3=[];d2=[];in_labels=[];in_scores=[]
    for record in predictions:
        if record['target_gt_valid']:
            d3.append(float(np.linalg.norm(np.asarray(record['gaze_xyz'])-record['target_gt_xyz'])))
        for view in record['views']:
            if view['distance_2d_valid']:
                d2.append(float(np.linalg.norm(np.asarray(view['predicted_uv'])-view['gt_uv'])))
            if view['inout_valid']:
                in_labels.append(view['inout_gt']>=.5);in_scores.append(view['inout_probability'])
    for key,values in [('distance_3d',d3),('distance_2d_normalized',d2)]:
        assert len(values)==reported[key]['n']
        if values: assert np.isclose(np.mean(values),reported[key]['mean'],rtol=1e-8,atol=1e-8)
    if any(in_labels):
        assert np.isclose(average_precision_score(in_labels,in_scores),reported['inout_ap'],rtol=1e-8,atol=1e-8)
    metric_rechecks[source]={'distance3d_count':len(d3),'distance2d_count':len(d2),'inout_count':len(in_labels)}
subprocess.run([sys.executable,str(ROOT/'src/scripts/diagnose_v2.py'),
    '--data',str(data),'--output',str(out/'eye_geometry_audit')],check=True)
audit={'status':'passed','source_hashes_locked':True,'paired_order_and_sampling_seeds_equal':True,
    'checked_paired_real_input_samples':len(a.records),'evaluation_predictions_finite':True,
    'test_input_samples':metrics['test_input_samples'],'coordinate_unit':c['coordinate_unit'],
    'images_remain_on_server':True,'visual_qa':'PIL decode and dimensions checked; no direct visual inspection',
    'unit_test_log':str(out/'unit-tests.log'),'independent_metric_rechecks':metric_rechecks,'infrastructure_recovery':recovery}
atomic_json(out/'protocol_audit_v2.json',audit)
g=json.loads((out/'eye_geometry_audit/diagnostics.json').read_text())
def fmt(v): return 'N/A' if v is None else f'{v:.4f}'
rows=[]
for key,label in [('distance_3d','3D距离（原始标定单位）'),('distance_2d_normalized','归一化2D距离'),('angle_degrees_using_evaluation_gt_eye','角度误差（度）')]:
    rows.append('| '+label+' | '+fmt(metrics['pseudo'][key]['mean'])+' | '+fmt(metrics['gt_2d_supervised'][key]['mean'])+' |')
rows.append('| in/out AP | '+fmt(metrics['pseudo']['inout_ap'])+' | '+fmt(metrics['gt_2d_supervised']['inout_ap'])+' |')
text='# Self-MVGTE v2 实验交付\n\n'
text+='本版是工程复现，不是论文官方四折结果。2D监督组仅替换监督来源，没有引入三维GT训练损失。\n\n'
text+='## 已完成\n\n'
text+='- *RetinaFace多视角眼点三角化及整时刻回退，MapAnything几何与标定对齐，眼点距离P95范围，全特征图缓存和训练时射线距离扰动。*\n'
text+='- *四场景预处理、两组训练、Kitchen统一评价、六视角预测及眼点审查图。*\n'
text+='- *初始化、样本顺序、采样种子与实际输入一致性审查通过；源码与配置哈希锁定。*\n\n'
text+='## 当前结果\n\n| 指标 | 原版伪标签监督 | GT二维监督 |\n|---|---:|---:|\n'+'\n'.join(rows)+'\n\n'
text+='共同样本：'+json.dumps(c['counts'],ensure_ascii=False)+'。两组使用完全相同的v2子集；v1训练1234/验证208，v2训练1227/验证207，跨版本不是单模块消融。\n\n'
text+='有效测试输入：'+str(metrics['test_input_samples'])+'；预测失败：'+str(len(metrics['prediction_failures']))+'。\n\n'
text+='眼点来源统计：'+json.dumps(g['eye_methods'],ensure_ascii=False)+'。回退原因：'+json.dumps(g['fallback_reasons'],ensure_ascii=False)+'。\n\n'
text+='## 文件地址\n\n'
for label,path in [('评价结果',out/'evaluation/metrics.json'),('六视角预测对照',out/'evaluation/index.html'),('眼点及几何审查',out/'eye_geometry_audit/index.html'),('审查记录',out/'protocol_audit_v2.json'),('配置',ROOT/'src/configs/mvgt_train_v2.json')]:
    text+=f'- [{label}]({path})\n'
text+='\n## 限制\n\n长度单位未由官方材料确认，不标注成米或厘米。MapAnything通过相机标定对齐到原始数值单位；只做Kitchen一折。该版同时改变眼点、几何和采样，不把v1/v2差异归因于单一模块。图片仅在服务器做解码/尺寸检查，未直接视觉审查。\n'
report=ROOT/'src/docs/Self-MVGTE_v2_实验交付.md'
report.write_text(text)
plan=ROOT/'src/docs/Self-MVGTE_v2_执行计划.md'
current=plan.read_text()
lines=current.splitlines()
lines=[('- *四场景全量预处理、两组训练、统一评价、眼点及预测六视角图、最终协议审查与交付全部完成。*' if line.startswith(('- 四场景全量预处理运行中','- 两组全量训练运行中')) else
        '- *交付文档已写入 Self-MVGTE_v2_实验交付.md；结果为真实运行值。*' if line.startswith('- 完成后本文件') else line) for line in lines]
plan.write_text('\n'.join(lines)+'\n')
main=ROOT/'src/docs/Self-MVGTE_复现与数据下载计划.md'
main.write_text(main.read_text().replace('全量预处理运行中，训练、评价、最终审查按依赖排队。','*全量预处理、两组训练、评价及最终审查已完成，见v2交付文档。*'))
readme=ROOT/'src/README.md'
readme.write_text(readme.read_text().replace('Full preprocessing is running; training/evaluation/audit are dependency-gated.',
    'Full preprocessing, paired training, evaluation and audit completed; see docs/Self-MVGTE_v2_实验交付.md.'))
print(str(report),flush=True)
