# 只读诊断：只用输入可得量(朝向角psi)做可靠度加权/鲁棒融合，与等权平均对比；检验psi与Face_vis标注的关系。3D GT仅评价。
# 运行(5090登录节点CPU即可): /mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/envs/selfmvgte/bin/python diag_direction_fusion_psi.py
import json,numpy as np,glob,collections
P='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/mvgt_preprocessed_full_v1'
M='/mnt/gpu09/disk1/zhuzhenghan/mvgt'
B=np.diag([-1.,-1.,1.])
def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def lookat(ray):
    z=unit(ray); x=unit(np.cross([0,1,0],z)); y=np.cross(z,x); return np.stack([x,y,z],1)
def ang(a,b): return np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1)))
gt={};fv={}
for f in glob.glob(M+'/Annotations/*/triangulate_3d/*.json'):
    sc=f.split('/')[-3]; s=f.split('/')[-1][:-5]
    for d in json.load(open(f)): gt[f'{sc}/{s}/{d["filename"]}']=d
    for a in json.load(open(f'{M}/Annotations/{sc}/{s}.json')):
        fv[f'{sc}/{s}/{a["filename"].split(".")[0]}']=[(a.get(f'Cam{c}') or {}).get('Face_vis') for c in range(1,7)]
res=collections.defaultdict(list); views=[]
for l in open(P+'/manifest.jsonl'):
    r=json.loads(l); sid=r['sample_id']; g=gt.get(sid)
    if not g or len(g.get('eye') or [])!=3 or len(g.get('target') or [])!=3: continue
    try: a=np.load(r.get('cache_path') or f"{P}/cache/{sid.replace('/','__')}.npz")
    except Exception: continue
    ids=np.where(a['head_available'])[0]; cd=a['camera_directions_gat']
    if len(cd)!=len(ids): continue
    Eh=a['eye_xyz_m'].astype(float)  # 输入可得的估计眼点(头框近似三角化)
    E=np.array(g['eye']);T=np.array(g['target']);u=unit(T-E)
    G=[];psi=[];size=[]
    for j,i in enumerate(ids):
        v=r['views'][i];K=np.array(v['K']);RT=np.array(v['RT']);R=RT[:,:3];t=RT[:,3]
        x1,y1,x2,y2=v['head_bbox_xyxy'];ray=unit(np.linalg.inv(K)@np.array([(x1+x2)/2,(y1+y2)/2,1.]))
        gw=R.T@(lookat(ray)@(B@unit(cd[j]))); C=-R.T@t
        p=ang(gw,C-Eh)  # 预测视线与"头->相机"夹角: 小=朝向相机(能看到脸)
        G.append(gw);psi.append(p);size.append(x2-x1)
        views.append((fv.get(sid,[None]*6)[i],p,ang(gw,u),r['scene']))
    G=np.array(G);psi=np.array(psi)
    out={}
    out['equal']=unit(G.mean(0))
    w=np.clip(np.cos(np.radians(psi)),0,None)+0.15; out['psi_weight']=unit((w[:,None]*G).sum(0))
    # 鲁棒IRLS: vMF+均匀混合, 3次迭代
    m=out['psi_weight']
    for _ in range(3):
        k=w*25.; lik=np.exp(k*(G@m-1)); resp=lik/(lik+0.2); m=unit(((w*resp)[:,None]*G).sum(0))
    out['psi_irls']=m
    for k,v in out.items(): res[(r['scene'],k)].append(ang(v,u))
    res[(r['scene'],'n_views')].append(len(G))
print('== Face_vis(标注,仅评价) vs 输入可得的朝向角psi 中位数, 以及逐视角方向误差中位数')
for f in [1,0,-1]:
    s=[x for x in views if x[0]==f]; print(f' Face_vis={f:2d} n={len(s)} psi med {np.median([x[1] for x in s]):.0f}deg  err med {np.median([x[2] for x in s]):.1f}')
print('== 按psi分箱的逐视角误差(全部场景)')
for lo,hi in [(0,45),(45,90),(90,135),(135,181)]:
    s=[x for x in views if lo<=x[1]<hi]; print(f' psi {lo:3d}-{hi:3d} n={len(s):5d} err med {np.median([x[2] for x in s]):.1f} mean {np.mean([x[2] for x in s]):.1f}')
print('== 融合方向均值误差(deg), 已含look-at校正')
for sc in ['Commons','Lab','Shop','Kitchen']:
    print(f' {sc:8s}', '  '.join(f'{k} {np.mean(res[(sc,k)]):.1f}' for k in ['equal','psi_weight','psi_irls']))
