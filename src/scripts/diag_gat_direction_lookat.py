# 只读诊断：GaT逐视角/融合方向误差，比较原始与look-at透视校正。3D GT仅用于评价。
# 运行(5090登录节点CPU即可): /mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/envs/selfmvgte/bin/python diag_gat_direction_lookat.py
import json,numpy as np,glob,sys,cv2
P='/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/outputs/mvgt_preprocessed_full_v1'
M='/mnt/gpu09/disk1/zhuzhenghan/mvgt'
B=np.diag([-1.,-1.,1.])
def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def rot_a2b(a,b):
    a,b=unit(a),unit(b); v=np.cross(a,b); c=a@b
    if np.linalg.norm(v)<1e-9: return np.eye(3)
    vx=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+vx+vx@vx/(1+c)
def lookat(ray):  # z->ray, keep camera y roughly down
    z=unit(ray); x=unit(np.cross([0,1,0],z)); y=np.cross(z,x); return np.stack([x,y,z],1)
gt={};fv={}
for f in glob.glob(M+'/Annotations/*/triangulate_3d/*.json'):
    sc=f.split('/')[-3]; s=f.split('/')[-1][:-5]
    for d in json.load(open(f)): gt[f'{sc}/{s}/{d["filename"]}']=d
    for a in json.load(open(f'{M}/Annotations/{sc}/{s}.json')):
        fv[f'{sc}/{s}/{a["filename"].split(".")[0]}']=[(a.get(f'Cam{c}') or {}).get('Face_vis') for c in range(1,7)]
rows=[];fused=[]
man=[json.loads(l) for l in open(P+'/manifest.jsonl')]
for r in man:
    sid=r['sample_id']; g=gt.get(sid)
    if not g or len(g.get('eye') or [])!=3 or len(g.get('target') or [])!=3: continue
    cp=r.get('cache_path') or f"{P}/cache/{sid.replace('/','__')}.npz"
    try: a=np.load(cp)
    except Exception: continue
    E=np.array(g['eye']);T=np.array(g['target']);gdir=unit(T-E)
    ha=a['head_available']; cd=a['camera_directions_gat']; ids=np.where(ha)[0]
    if len(cd)!=len(ids): continue
    W={'raw':[],'look':[],'rot':[]}; per=[]
    for j,i in enumerate(ids):
        v=r['views'][i]; K=np.array(v['K']); RT=np.array(v['RT']); R=RT[:,:3]; t=RT[:,3]
        Xc=R@E+t; ray=unit(Xc)  # use GT-free? use bbox centre ray instead:
        x1,y1,x2,y2=v['head_bbox_xyxy']; ray=unit(np.linalg.inv(K)@np.array([(x1+x2)/2,(y1+y2)/2,1.]))
        off=np.degrees(np.arccos(ray[2]))
        gc=B@unit(cd[j])
        cand={'raw':gc,'look':lookat(ray)@gc,'rot':rot_a2b(np.array([0,0,1.]),ray)@gc}
        errs={}
        for k,vv in cand.items():
            w=R.T@vv; W[k].append(w); errs[k]=np.degrees(np.arccos(np.clip(w@gdir,-1,1)))
        face=fv.get(sid,[None]*6)[i]
        rows.append(dict(scene=r['scene'],off=off,face=face,**errs))
        per.append((face,{k:R.T@cand[k] for k in cand}))
    f={}
    for k in W:
        f[k+'_mean']=np.degrees(np.arccos(np.clip(unit(np.mean(W[k],0))@gdir,-1,1)))
        fr=[p[1][k] for p in per if p[0]==1] or [p[1][k] for p in per if p[0]==0] or [p[1][k] for p in per]
        f[k+'_frontal']=np.degrees(np.arccos(np.clip(unit(np.mean(fr,0))@gdir,-1,1)))
        f[k+'_oraclebest']=min(np.degrees(np.arccos(np.clip(unit(p[1][k])@gdir,-1,1))) for p in per)
    dT=np.linalg.norm(T-E)
    for k in W:
        u=unit(np.mean(W[k],0)); f[k+'_oracleDist_err']=np.linalg.norm(E+dT*u-T)
    f['dT']=dT
    f['stored']=np.degrees(np.arccos(np.clip(unit(a['direction_world'])@gdir,-1,1)))
    f['scene']=r['scene'];f['split']=r['split'];fused.append(f)
import collections

for sc in ['Commons','Lab','Shop','Kitchen']:
    s_=[x for x in fused if x['scene']==sc]
    print(sc, 'n',len(s_),'eye-target dist mean %.1f'%np.mean([x['dT'] for x in s_]),
      '| GT eye + GT distance + fused dir -> 3D err: raw %.1f  look %.1f  (oracle-best view look %.1f deg)'%(
      np.mean([x['raw_oracleDist_err'] for x in s_]),np.mean([x['look_oracleDist_err'] for x in s_]),np.mean([x['look_oraclebest'] for x in s_])))
