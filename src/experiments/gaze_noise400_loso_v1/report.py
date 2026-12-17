"""Equal-weight held-out-scene macro mean per seed, then cross-seed dispersion."""
import json,csv,statistics as st
from . import inputs as inp
from cvgte.training import atomic_json,file_hash

def aggregate():
    values=[]
    for fold in inp.FOLDS:
        base=inp.BASE/fold;p=json.loads((base/'protocol.json').read_text())
        assert p['policy']==inp.POLICY and p['sources']==inp.sources() and p['dependencies']==inp.dependencies()
        expected_count=p['split_audit']['counts']['test']
        for seed in inp.SEEDS:
            d=base/f'seed{seed}'/'C0400';m=json.loads((d/'evaluation/metrics.json').read_text());h=json.loads((d/'history.json').read_text())
            assert m['status']=='complete' and m['protocol_sha256']==file_hash(base/'protocol.json')
            assert m['selected_checkpoint']=='best_3d.pt' and m['epoch']==min(h,key=lambda x:x['val']['distance_3d_cm'])['epoch']
            assert m['test_samples']==expected_count==m['predicted_samples']+m['input_abstentions']
            for decoder in inp.POLICY['decoders']:
                metric=m['metrics'][decoder]
                values.append(dict(fold=fold,seed=seed,decoder=decoder,distance_3d_cm=metric['distance_3d']['mean'],
                    distance_2d=metric['distance_2d_normalized']['mean'],inout_ap=metric['inout_ap'],
                    best_epoch=m['epoch'],epochs=len(h),val_distance_3d_cm=m['val_distance_3d_cm'],test_samples=m['test_samples'],
                    metric_3d_samples=metric['distance_3d']['n'],abstentions=m['input_abstentions'],
                    median_epoch_seconds=st.median(x['train_seconds']+x['val_seconds'] for x in h)))
    macros=[]
    for seed in inp.SEEDS:
        selected=[v for v in values if v['seed']==seed and v['decoder']=='global_mean'];assert len(selected)==4
        macros.append(dict(seed=seed,**{k:st.mean(v[k] for v in selected) for k in ['distance_3d_cm','distance_2d','inout_ap']}))
    summary={k:dict(mean=st.mean(v[k] for v in macros),std_population=st.pstdev(v[k] for v in macros)) for k in ['distance_3d_cm','distance_2d','inout_ap']}
    atomic_json(inp.BASE/'summary.json',dict(status='complete',primary=summary,seed_macro=macros,per_fold=values,note=inp.POLICY['caveat']))
    with (inp.BASE/'per_fold.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    lines=['# N025轻噪声400点：四折留场景双seed','',
        '固定sigma=0.0025S；每折从头训练；验证3D误差选checkpoint。先四场景宏平均，再双seed均值/总体标准差。','',
        '|测试场景|seed|测试3D cm|2D norm|AP|最佳/总轮数|秒/轮|拒绝数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in values:
        if v['decoder']=='global_mean':lines.append(f'|{v["fold"]}|{v["seed"]}|{v["distance_3d_cm"]:.3f}|{v["distance_2d"]:.4f}|{v["inout_ap"]:.4f}|{v["best_epoch"]}/{v["epochs"]}|{v["median_epoch_seconds"]:.1f}|{v["abstentions"]}|')
    d=summary['distance_3d_cm'];lines+=['',f'四折双seed 3D：{d["mean"]:.3f} ± {d["std_population"]:.3f} cm。','',
        '历史无噪声C0400按验证loss选checkpoint；本轮按验证3D误差选择，因此与历史结果的差异不等于纯噪声收益。已有测试场景此前已被查看，本轮是补充泛化验证。']
    (inp.BASE/'report.md').write_text('\n'.join(lines)+'\n')
    print('LOSO_COMPLETE',json.dumps(summary),flush=True)
