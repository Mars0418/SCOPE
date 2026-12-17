"""Aggregate the two seeds without conflating them with scene-held-out runs."""
import csv
import json
import numpy as np
from cvgte.training import atomic_json,read_jsonl
from cvgte.evaluation import metrics_for
from . import inputs as inp
from .run import run_dir


def aggregate():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    inp.verify()
    results={};predictions={};missing=[]
    for variant in inp.VARIANTS:
        for seed in inp.SEEDS:
            p=run_dir(variant,seed)/'evaluation/metrics.json'
            if not p.exists():missing.append(dict(variant=variant,seed=seed));continue
            result=json.loads(p.read_text());assert result['status']=='complete'
            results[variant,seed]=result
            predictions[variant,seed]=read_jsonl(p.parent/'predictions_global_mean.jsonl')
    if missing:
        atomic_json(inp.OUT/'summary.json',dict(status='incomplete',completed=len(results),missing=missing))
        print('BEST3D_INCOMPLETE',json.dumps(missing),flush=True)
        return
    common=set.intersection(*[{r['sample_id'] for r in rr if r['status']=='predicted'} for rr in predictions.values()])
    raw=[];table=[]
    for variant in inp.VARIANTS:
        for seed in inp.SEEDS:
            r=results[variant,seed];m=r['metrics']['global_mean'];d=run_dir(variant,seed)
            h=json.loads((d/'history.json').read_text())
            cm=metrics_for([p for p in predictions[variant,seed] if p['sample_id'] in common],'cm')
            raw.append(dict(variant=variant,seed=seed,best_3d_epoch=r['epoch'],
                best_loss_epoch=min(h,key=lambda x:x['val']['loss'])['epoch'],epochs=len(h),
                validation_3d_cm=r['validation_3d_cm'],test_3d_cm=m['distance_3d']['mean'],
                test_2d=m['distance_2d_normalized']['mean'],test_ap=m['inout_ap'],
                test_loss=r['test_loss'],test_kl=r['test_kl'],test_bce=r['test_bce'],
                common_test_3d_cm=cm['distance_3d']['mean'],abstentions=r['input_abstentions'],
                mean_epoch_seconds=float(np.mean([x['train_seconds']+x['val_seconds'] for x in h]))))
        rows=[x for x in raw if x['variant']==variant]
        row=dict(variant=variant,**inp.VARIANTS[variant])
        for key in ['test_3d_cm','test_2d','test_ap','test_loss','common_test_3d_cm','mean_epoch_seconds']:
            values=[x[key] for x in rows];row[key+'_mean']=float(np.mean(values));row[key+'_std_population']=float(np.std(values))
        table.append(row)
    atomic_json(inp.OUT/'summary.json',dict(status='complete',table=table,seed_metrics=raw,
        common_success_ids=sorted(common),protocol=inp.POLICY,
        limitation='Two seeds, fixed pooled sample split; not directly comparable with scene-held-out macro averages.'))
    for name,data in [('table.csv',table),('per_seed.csv',raw)]:
        with (inp.OUT/name).open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=['# 混合划分 F01–F12：按 validation 3D 选择 checkpoint','',
        '完全复用1720/215/215划分，seed42/43。均值±总体标准差；不与留场景四折混排。',
        '训练和早停以validation 3D误差选模，test仅用于训练结束后的评估。','',
        '|组|监督|打分器|选点|Test 3D cm↓|AP↑|','|---|---|---|---|---:|---:|']
    for r in table:
        lines.append(f'|{r["variant"]}|{r["supervision"]}|{r["scorer"]}|{r["sampler"]}|{r["test_3d_cm_mean"]:.3f} ± {r["test_3d_cm_std_population"]:.3f}|{r["test_ap_mean"]:.4f}|')
    (inp.OUT/'report.md').write_text('\n'.join(lines)+'\n')
    with PdfPages(inp.OUT/'training_curves.pdf') as pdf:
        for variant in inp.VARIANTS:
            fig,axes=plt.subplots(2,4,figsize=(16,7))
            for i,seed in enumerate(inp.SEEDS):
                d=run_dir(variant,seed);h=json.loads((d/'history.json').read_text())
                initial=json.loads((d/'initial_validation.json').read_text())
                for j,key in enumerate(['loss','kl','inout_bce','distance_3d_cm']):
                    ax=axes[i,j]
                    if key!='distance_3d_cm':ax.plot([e['epoch'] for e in h],[e['train'][key] for e in h],label='Train')
                    ax.plot([0]+[e['epoch'] for e in h],[initial['val'][key]]+[e['val'][key] for e in h],label='Validation')
                    ax.axvline(results[variant,seed]['epoch'],color='gray',linestyle=':',label='Best 3D')
                    ax.set_title(f'{variant} seed{seed} | {key}');ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.tight_layout();fig.savefig(inp.OUT/f'{variant}_curves.png',dpi=150);pdf.savefig(fig);plt.close(fig)
    print('BEST3D_ALL_COMPLETE',json.dumps(table),flush=True)
