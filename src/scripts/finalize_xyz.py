"""Server-only final audit and delivery document for completed XYZ experiments."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cvgte.training import atomic_json, file_hash, read_jsonl
from cvgte.xyz_data import INPUT_KEYS, canonical_inputs
from cvgte.model_xyz import MultiViewXYZDecoder
from cvgte.xyz_experiment import comparison_report, ROOT, OUTPUT
from cvgte.evaluation import metrics_for

out=OUTPUT
comparison=json.loads((out/'comparison.json').read_text())
records=read_jsonl(out/'manifest.jsonl')
assert comparison['counts']==dict(train=1234,val=208,test=582)
assert file_hash(out/'initial_state.pt')==comparison['initial_state_sha256']
assert file_hash(out/'manifest.jsonl')==comparison['paired_manifest_sha256']
for name,digest in comparison['source_sha256'].items():
    assert file_hash(ROOT/'src/cvgte'/name)==digest,name
locked=json.loads((ROOT/'outputs/compare_full_v1/comparison.json').read_text())
old={r['sample_id']:r for r in read_jsonl(locked['paired_manifest'])}
assert {(r['sample_id'],r['split']) for r in records}=={(r['sample_id'],r['split']) for r in old.values()}
pseudo={r['sample_id']:r for r in read_jsonl(out/'labels_pseudo.jsonl')}
assert file_hash(out/'labels_pseudo.jsonl')==comparison['pseudo_labels_sha256']
prep=json.loads((out/'prepare_summary.json').read_text())
assert file_hash(prep['gt_labels2d_path'])==comparison['gt_labels_sha256']
for i,row in enumerate(records):
    sid=row['sample_id']
    with np.load(row['cache_path'],allow_pickle=False) as cache:
        assert set(cache.files)==set(INPUT_KEYS)|{'provenance_digest'},sid
        assert str(cache['provenance_digest'])==comparison['cache_provenance_digest'],sid
        expected=canonical_inputs(row)
        for key in expected:
            np.testing.assert_allclose(cache[key],expected[key],atol=1e-5,err_msg=sid+':'+key)
        assert cache['semantic'].shape==(6,1024,32,32),sid
        assert np.isfinite(cache['semantic']).all(),sid
    with np.load(old[sid]['cache_path'],allow_pickle=False) as prior:
        for key in ('uv','location_valid','inout','inout_valid'):
            np.testing.assert_array_equal(np.asarray(pseudo[sid][key]),prior['pseudo_'+key])
    if (i+1)%200==0:print(json.dumps(dict(audited_caches=i+1)),flush=True)
history={s:json.loads((out/s/'history.json').read_text()) for s in ('pseudo','gt')}
for a,b in zip(history['pseudo'],history['gt']):
    assert a['epoch']==b['epoch'] and a['order_sha256']==b['order_sha256']
for source in ('pseudo','gt'):
    run=json.loads((out/source/'run.json').read_text())
    assert run['status']=='complete',source
    ckpt=torch.load(out/source/'best.pt',map_location='cpu',weights_only=True)
    assert ckpt['initial_state_sha256']==comparison['initial_state_sha256']
    assert ckpt['paired_manifest_sha256']==comparison['paired_manifest_sha256']
    assert ckpt['epoch']==min(history[source],key=lambda r:r['val']['loss'])['epoch']
current={s:read_jsonl(out/'evaluation'/('predictions_'+s+'.jsonl')) for s in ('pseudo','gt')}
metrics=json.loads((out/'evaluation/metrics.json').read_text())
for source,key in [('pseudo','pseudo'),('gt','gt_2d_supervised')]:
    assert len(current[source])==582
    regenerated=metrics_for(current[source],'raw_calibration_unit')
    assert regenerated==metrics[key]
    for record in current[source]:
        point=np.asarray(record['gaze_xyz'],float)
        if record['target_gt_valid']:
            np.testing.assert_allclose(np.linalg.norm(point-np.asarray(record['target_gt_xyz'])),record['distance_3d'],rtol=1e-6)
        source_views={v['camera']:v for v in old[record['sample_id']]['views']}
        for view in record['views']:
            if view['distance_2d_valid']:
                np.testing.assert_allclose(np.linalg.norm(np.asarray(view['predicted_uv'])-view['gt_uv']),view['distance_2d'])
            calibrated=source_views[view['camera']]['RT']
            z=np.asarray(calibrated)[2,:3]@point+np.asarray(calibrated)[2,3]
            assert (z>0)==view['predicted_in_front']
images=[]
for path in list((out/'evaluation/montages').glob('*.jpg'))+[out/'evaluation/training_curves.png']:
    with Image.open(path) as handle:
        handle.load();images.append(dict(path=str(path),size=list(handle.size),mode=handle.mode))
comparison_report(out,current)
audit=dict(status='complete',all_cache_inputs_audited=len(records),locked_split_counts=comparison['counts'],
    pseudo_labels_exact_copy=True,source_and_initialization_locked=True,
    shared_epoch_orders_checked=min(map(len,history.values())),evaluation_recomputed=True,
    trainable_parameters=comparison['parameter_count'],server_images_decoded=images,
    visual_qa='Decoded on server; no image export or human visual review performed',
    coordinate_unit='raw_calibration_unit',no_3d_gt_training=True)
backbone=json.loads((out/'backbone_verification.json').read_text())
assert backbone['status']=='complete' and backbone['actual_dino_parameters_frozen']
audit['actual_frozen_dino_verification']=backbone
atomic_json(out/'protocol_audit.json',audit)
description=[
'# 多视角 DINO→XYZ 首轮交付','',
'## 已完成','',
'- *独立 decoder、冻结 DINO 输入缓存与两种 2D 监督训练。*',
'- *25 项单元/回归测试与 8 样本拟合门槛通过。*',
'- *1234 train / 208 val / 582 Kitchen test，同初始化、同样本顺序，3D GT 只评价。*',
'- *完整训练、指标、训练曲线、六视角可视化及旧架构对照。*',
'- *全部输入缓存、原始伪标签一致性和评价重计算审计通过。*','',
'## 结果','',
(out/'evaluation/comparison.md').read_text(),'',
'## 边界','',
'- 仅 Kitchen 单折；不代表论文四折复现。',
'- 首轮结果：直接 XYZ 两组的 3D/2D/角度误差均高于射线架构，in/out AP 也较低；当前设置尚不能替代几何先验。',
'- GT 训练重投影损失有明显波动，最终选第 13 epoch；pseudo 选第 18 epoch，不按测试结果调参。',
'- 冻结 DINO 抽检：匹配历史 TF32 计算精度后，6 视角特征与缓存最大差异为 0；新模型不加载几何模块。',
'- backbone_verification.json 记录精度排查；旧失败诊断日志保留，当前核对已通过。',
'- 模型总 trainable parameters: '+str(comparison['parameter_count'])+'，与旧架构不同。',
'- 新模型不输入 GaT/眼点/深度；复用伪标签保留历史方向筛选。',
'- 伪标签跨视角可能不一致，因此直接 XYZ 未必能拟合所有二维标签；soft in/out BCE 也有非零熵下限。',
'- 只有单个有效 2D 视角的样本不能仅靠重投影唯一确定深度；本模型依赖多视角训练和学到的先验。',
'- 图像已在服务器校验可解码，尚未人工视觉检查；无图像导出本地。','',
'## 文件地址','',
str(out/'evaluation/index.html'),str(out/'evaluation/metrics.json'),
str(out/'evaluation/training_curves.png'),str(out/'evaluation/architecture_comparison.json'),
str(out/'pseudo/best.pt'),str(out/'gt/best.pt'),str(out/'protocol_audit.json'),'',
'## 运行','',
'PYTHONPATH='+str(ROOT/'src')+' '+str(ROOT/'envs/selfmvgte/bin/python')+
' -m cvgte.xyz_experiment refresh-comparison','',
'以上命令只刷新已有预测的架构比较，不重新训练；若 v2 当时尚未完成，可完成后运行。',
]
(ROOT/'src/docs/DINO_XYZ_首轮交付.md').write_text('\n'.join(description)+'\n')
plan=ROOT/'src/docs/DINO_XYZ_实施计划.md'
text=plan.read_text()
text=text.replace('- 已提交完整缓存、同初始化双组训练及评价：3105→3106/3107→3108。当前仍待运行完成。',
                  '- *完整缓存、同初始化双组训练及评价已完成；详情见首轮交付。*')
text=text.replace('- 完成评价、训练曲线、六视角图像和旧架构比较；更新本计划完成项为斜体。',
                  '- *评价、训练曲线、六视角图像、旧架构比较和最终协议审计已完成。*')
plan.write_text(text)
print(json.dumps(audit),flush=True)
