"""Read-only history snapshots and remote-only scientific curve plots."""
import os
from pathlib import Path
R=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
O=R/'outputs/egobody_gaze400_noh52_v1'
V=O/'curves';V.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(V/'matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import json,datetime,hashlib,math,csv,shutil,html
from zoneinfo import ZoneInfo
now=datetime.datetime.now(ZoneInfo('America/New_York'))
D=V/now.strftime('%Y%m%d_%H%M%S_EDT');D.mkdir()
selection=O/'single_seed_amendment_20261026/manifest.json'
m=json.loads(selection.read_text());rows=[];flat=[]
for key in m['selected_keys']:
    fold,seed=key.rsplit('_s',1);p=O/fold/f'seed{seed}'/'C0400/history.json';raw=p.read_bytes();hist=json.loads(raw)
    assert hist and [x['epoch'] for x in hist]==list(range(1,len(hist)+1))
    for x in hist:
        assert all(math.isfinite(x[s][k]) for s in ['train','val'] for k in ['loss','kl','inout_bce','direction'])
        flat.append(dict(fold=fold,seed=int(seed),epoch=x['epoch'],**{s+'_'+k:x[s][k] for s in ['train','val'] for k in ['loss','kl','inout_bce','direction']},val_distance_3d_cm=x['val']['distance_3d_cm']))
    best=min(hist,key=lambda x:x['val']['distance_3d_cm'])
    rows.append(dict(key=key,fold=fold,seed=int(seed),history=hist,history_path=str(p),history_sha256=hashlib.sha256(raw).hexdigest(),best_3d_epoch=best['epoch'],best_3d_cm=best['val']['distance_3d_cm']))
assert len(rows)==11
snapshot=dict(checked=now.isoformat(),timezone='America/New_York',selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),epoch_zero_excluded=True,smoothing=False,runs=rows)
(D/'snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
with (D/'curves.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
shutil.copy2(__file__,D/Path(__file__).name)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
maxep=max(len(r['history']) for r in rows)
colors={'train':'#2563eb','val':'#e76f24'}
plots=[('loss','Total loss','loss'),('kl','KL spatial loss (unweighted)','kl'),('inout','In/out BCE','inout_bce'),('direction','Auxiliary direction loss','direction'),('val_3d','Validation 3D mean error (cm)','distance_3d_cm')]
for name,title,metric in plots:
    fig,axs=plt.subplots(4,3,figsize=(16,13.5),sharex=True,sharey=True)
    axes=axs.ravel();all_y=[]
    for ax,r in zip(axes,rows):
        h=r['history'];ep=[x['epoch'] for x in h]
        if name=='val_3d':
            vals=[x['val'][metric] for x in h];all_y+=vals
            ax.plot(ep,vals,color=colors['val'],linewidth=2,marker='o',markersize=3)
            ax.scatter([r['best_3d_epoch']],[r['best_3d_cm']],marker='*',s=105,color='#159570',zorder=4)
        else:
            for split in ['train','val']:
                vals=[x[split][metric] for x in h];all_y+=vals
                ax.plot(ep,vals,color=colors[split],linewidth=2,marker='o',markersize=2.8)
        ax.axvline(r['best_3d_epoch'],color='#159570',linewidth=1.1,linestyle='--',alpha=.8)
        ax.set_title(f"{r['fold']} | seed {r['seed']} | {len(h)} epochs",loc='left',pad=9)
        ax.grid(True,color='#e2e8f0',linewidth=.7);ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.set_xlim(.5,maxep+.5)
        ax.tick_params(labelbottom=True,labelleft=True)
        ax.set_xlabel('Completed epoch')
    if name=='val_3d':axes[0].set_ylim(max(0,min(all_y)-3),max(all_y)+3)
    else:axes[0].set_ylim(0,max(all_y)*1.09)
    for ax in axes[:11]:ax.set_ylabel('Mean error (cm)' if name=='val_3d' else title)
    axes[11].axis('off')
    legend=[Line2D([0],[0],color=colors['train'],lw=2,label='Training'),Line2D([0],[0],color=colors['val'],lw=2,label='Validation'),Line2D([0],[0],color='#159570',linestyle='--',lw=1.2,label='Best validation 3D epoch')]
    if name=='val_3d':legend=legend[1:]+[Line2D([0],[0],marker='*',color='#159570',ls='',markersize=10,label='Best validation 3D')]
    axes[11].legend(handles=legend,loc='upper left',frameon=False,fontsize=12)
    note='Raw epoch means; no smoothing.\nEpoch 0 excluded.\nSame scales across panels.\n\nCheckpoint / early stopping:\nvalidation 3D error, patience 10.\n\nValidation folds differ; these\nare not held-room test scores.'
    axes[11].text(.02,.57,note,transform=axes[11].transAxes,va='top',fontsize=10.5,color='#475569',linespacing=1.5)
    fig.suptitle('EgoBody N025 — '+title,x=.055,y=.985,ha='left',fontsize=20,fontweight='bold')
    fig.text(.055,.955,now.strftime('Snapshot: %Y-%m-%d %H:%M:%S %Z')+' | 11 retained runs | Total loss = 10 KL + BCE + direction',fontsize=11,color='#475569')
    fig.subplots_adjust(left=.055,right=.985,bottom=.055,top=.915,hspace=.55,wspace=.25)
    for suffix in ['png','svg','pdf']:fig.savefig(D/(name+'.'+suffix),dpi=150)
    plt.close(fig)
summary=[]
for r in rows:
    h=r['history'];summary.append(dict(fold=r['fold'],seed=r['seed'],epochs=len(h),train_loss_first=h[0]['train']['loss'],train_loss_last=h[-1]['train']['loss'],val_loss_first=h[0]['val']['loss'],val_loss_last=h[-1]['val']['loss'],best_3d_epoch=r['best_3d_epoch'],best_3d_cm=r['best_3d_cm']))
(D/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
timestamp=html.escape(now.strftime('%Y年%m月%d日 %H:%M:%S %Z'))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Cache-Control" content="no-store"><title>EgoBody训练曲线</title><style>*{box-sizing:border-box}body{margin:0;background:#f4f7fb;color:#182538;font:16px/1.6 system-ui,-apple-system,sans-serif}main{max-width:1600px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 8px}p{margin:8px 0;color:#475569}.tabs{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0 14px}button{background:white;border:1px solid #ced8e5;padding:10px 18px;border-radius:8px;cursor:pointer;font-size:15px}button.active{background:#173c78;color:white;border-color:#173c78}.card{background:white;border:1px solid #dde5ee;border-radius:14px;padding:12px}img{width:100%;height:auto;display:block}.legend{display:flex;gap:24px;flex-wrap:wrap;font-size:14px;margin:12px 0}.blue{color:#2563eb}.orange{color:#e76f24}.green{color:#159570}a{color:#1d4ed8}footer{margin:16px 0;font-size:14px}.links{display:flex;gap:20px;margin:12px 0}@media(max-width:800px){main{padding:14px}.card{overflow-x:auto}.card img{min-width:1000px}}</style><main><h1>EgoBody · 11组训练曲线</h1><p>'''+timestamp+''' 的完整轮次快照。N025轻噪声，每个划分保留一个seed。</p><p>总loss = 10 × KL + in/out BCE + 辅助方向loss。曲线使用原始每轮均值，未平滑。</p><div class="legend"><span class="blue">● 训练</span><span class="orange">● 验证</span><span class="green">┆ 最佳验证3D误差所在轮次</span></div><div class="tabs"><button class="active" data-key="loss">总loss</button><button data-key="kl">KL空间loss</button><button data-key="inout">In/out BCE</button><button data-key="direction">方向loss</button><button data-key="val_3d">验证3D误差</button></div><div class="card"><a id="full" href="loss.svg" target="_blank"><img id="plot" src="loss.png" width="2400" height="2025" alt="11组EgoBody训练和验证loss曲线"></a></div><div class="links"><a id="svg" href="loss.svg" target="_blank">查看矢量大图</a><a id="pdf" href="loss.pdf" target="_blank">查看PDF</a><a href="curves.csv">原始曲线数据CSV</a></div><footer>绿色虚线按验证3D误差选取；模型选权重和早停也按该误差，连续10轮未严格改善即停止。初始epoch 0不计入图中。不同折验证集不同，这些曲线不是留出房间的测试结果。图表与数据保存在5090，通过SSH转发查看。</footer></main><script>for(const b of document.querySelectorAll('button'))b.onclick=()=>{document.querySelectorAll('button').forEach(x=>x.classList.remove('active'));b.classList.add('active');const k=b.dataset.key;document.getElementById('plot').src=k+'.png';document.getElementById('plot').alt=b.textContent+'曲线';document.getElementById('full').href=k+'.svg';document.getElementById('svg').href=k+'.svg';document.getElementById('pdf').href=k+'.pdf'}</script></html>'''
(D/'index.html').write_text(page)
(V/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url='+D.name+'/index.html"><a href="'+D.name+'/index.html">查看最新曲线</a>')
print(json.dumps(dict(directory=str(D),relative_url=D.name+'/index.html',snapshot=now.isoformat(),runs=summary),ensure_ascii=False),flush=True)
