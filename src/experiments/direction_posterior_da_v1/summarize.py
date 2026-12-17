import json,numpy as np,collections
from scipy.stats import spearmanr
O='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/direction_posterior_da_v1'
P=[json.loads(l) for l in open(O+'/per_sample.jsonl')]
V=['W1','equal','vmf_lin','vmf_lin_robust','vmf_lin_robust_bias','vmf_mlp_robust_bias','oracle_best_view']
folds=['Commons','Kitchen','Lab','Shop'];S={}
for f in folds:
    rs=[r for r in P if r['fold']==f];S[f]={}
    for v in V:
        e=np.array([r[v]['err'] for r in rs]);d=dict(mean=e.mean(),median=np.median(e),lt5=(e<5).mean())
        if 'nll' in rs[0][v]:
            c=np.array([r[v]['cdf'] for r in rs]);k=np.array([r[v]['kappa'] for r in rs])
            d.update(nll=np.mean([r[v]['nll'] for r in rs]),cov68=(c<=.68).mean(),cov95=(c<=.95).mean(),rho=spearmanr(k,e).correlation if k.std()>0 else np.nan)
        S[f][v]={a:float(b) for a,b in d.items()}
S['macro']={v:{k:float(np.nanmean([S[f][v][k] for f in folds])) for k in S['Commons'][v]} for v in V}
by=collections.defaultdict(list)
for r in P:by[min(r['n_facing'],3)].append(r)
S['by_n_facing']={str(k):dict({v:float(np.mean([r[v]['err'] for r in rs])) for v in V},n=len(rs)) for k,rs in sorted(by.items())}
json.dump(S,open(O+'/summary.json','w'),indent=1)
print('%-22s %6s %6s %5s %6s %5s %5s %6s'%('variant','mean','med','<5','nll','c68','c95','rho'))
for v in V:
    m=S['macro'][v];print('%-22s %6.2f %6.2f %5.2f %6s %5s %5s %6s'%(v,m['mean'],m['median'],m['lt5'],'%.2f'%m['nll'] if 'nll' in m else '-','%.2f'%m['cov68'] if 'cov68' in m else '-','%.2f'%m['cov95'] if 'cov95' in m else '-','%.2f'%m['rho'] if 'rho' in m else '-'))
for f in folds:print(f,{v:round(S[f][v]['mean'],2) for v in V})
print(json.dumps(S['by_n_facing']))
