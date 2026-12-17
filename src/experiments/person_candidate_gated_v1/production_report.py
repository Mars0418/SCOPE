"""Stage summaries and curves; update only this experiment's block in the sole report."""
import json,fcntl,datetime,hashlib
from pathlib import Path
import numpy as np
from .production_data import *
RUNS=[('MVGT',f,s) for f in FOLDS for s in [42,43]]+[(d,f,s) for d,f in [('GFIE','official'),('EgoBody','wearer10')] for s in [42,43]]

def report(stage):
 result=[]
 for dataset,fold,seed in RUNS:
  folder=stage_dir(dataset,fold,seed,stage);r=json.loads((folder/'completed.json').read_text());assert r['status']=='complete'
  for name in ['best_angle.pt','best_loss.pt','loss_curve.png']:
   if not (folder/name).is_file():raise FileNotFoundError(folder/name)
  result.append(r)
 directory=OUT/'reports';directory.mkdir(parents=True,exist_ok=True)
 payload=dict(status='complete',stage=stage,runs=result,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 save_json(directory/(stage+'_summary.json'),payload)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(3,4,figsize=(17,11))
 for ax,(dataset,fold,seed) in zip(axes.flat,RUNS):
  h=json.loads((stage_dir(dataset,fold,seed,stage)/'history.json').read_text());ep=[x['epoch'] for x in h]
  ax.plot(ep,[x['train_loss'] for x in h],label='train');ax.plot(ep,[x['validation_loss'] for x in h],label='val')
  ax.set_title(f'{dataset} {fold} seed {seed}');ax.set_xlabel('Epoch');ax.set_ylabel('Radians' if stage=='initial' else 'Total loss');ax.grid(alpha=.25);ax.legend()
 fig.tight_layout();curve=directory/(stage+'_all_loss_curves.png');fig.savefig(curve,dpi=160);plt.close(fig)
 lines=['## 新人物—候选架构：'+('第一阶段初始方向' if stage=='initial' else '第二阶段交互定位'),'',
  '方向损失使用弧度；角度指标以度汇报，眼点与模型输入一致。MVGT四折，GFIE全帧官方划分，EgoBody新佩戴者划分76117/17058/31582。',
  'MVGT沿用当前适配器的E_ref输入口径：2150个源样本中334个缺三角化眼点，逐项登记为输入不可用，不补造眼点；各折有效评估数见JSON。GFIE与EgoBody不抽帧。',
  '本轮seed42/43，GaT与SigLIP2冻结；第一阶段选择验证角度最小checkpoint；第二阶段保留best_angle和best_loss。','']
 if stage=='initial':
  lines+=['| 数据集/折 | seed | 选中epoch | 验证角度° | 测试角度° | 测试loss(rad) |','|---|---:|---:|---:|---:|---:|']
  for r in result:
   x=r['results']['best_angle'];lines.append(f"| {r['dataset']}/{r['fold']} | {r['seed']} | {x['epoch']} | {x['validation']['angle_deg']['mean']:.4f} | {x['test']['angle_deg']['mean']:.4f} | {x['test']['loss_radians']:.6f} |")
  lines+=['','MVGT四折等权平均（每个seed独立）：']
  for seed in [42,43]:
   x=[r['results']['best_angle']['test']['angle_deg']['mean'] for r in result if r['dataset']=='MVGT' and r['seed']==seed]
   lines.append(f'- seed{seed}：{np.mean(x):.4f}°。')
 else:
  lines+=['| 数据集/折 | seed | 选模 | 初始角度° | 最终角度° | 3D误差cm |','|---|---:|---|---:|---:|---:|']
  for r in result:
   for selection in ['best_angle','best_loss']:
    x=r['results'][selection]['test'];d=x['decoders']['global_mean'];lines.append(f"| {r['dataset']}/{r['fold']} | {r['seed']} | {selection} | {x['angle_deg']['mean']:.4f} | {d['angle_deg']['mean']:.4f} | {d['distance_3d_cm']['mean']:.4f} |")
 lines+=['',f'Loss曲线：`{curve}`。',f'逐run证据：`{directory/(stage+"_summary.json")}`。','']
 block='\n'.join(lines);start=f'<!-- PCG_FULL_V1_{stage}_BEGIN -->';end=f'<!-- PCG_FULL_V1_{stage}_END -->'
 report_path=ROOT/'outputs/CVGTE_最新实验结果.md';lock=(ROOT/'outputs/_reporting/person_candidate_full_v1.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
 old=report_path.read_text();newblock=start+'\n'+block+end
 if start in old:
  a=old.index(start);b=old.index(end,a)+len(end);new=old[:a]+newblock+old[b:]
 else:new=old+'\n\n'+newblock+'\n'
 backup=directory/(stage+'_report_before.md');backup.write_text(old)
 tmp=report_path.with_suffix('.pcg.tmp');tmp.write_text(new);tmp.replace(report_path)
 save_json(ROOT/'outputs/_reporting/person_candidate_full_v1.json',dict(stage=stage,summary=str(directory/(stage+'_summary.json')),curve=str(curve),report=str(report_path),historical_bytes_preserved=True))
 print(json.dumps(payload),flush=True)
if __name__=='__main__':
 import sys;report(sys.argv[1])
