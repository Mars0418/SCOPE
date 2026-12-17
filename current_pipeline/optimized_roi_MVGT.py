import numpy as np,torch
from bench import ROOT,OUT,read,tensor
from mvgt_inputs_fast import Inputs
from mvgt_geometry_fast import supported, voxel_points
from mvgt_pi_fast import GeometryPi3X
from concurrent.futures import ThreadPoolExecutor
import time
MODE="overlap"
_CPU=ThreadPoolExecutor(max_workers=1,thread_name_prefix="scope-geometry")
from cvgte import direction_swap_experiment as ds,w_series as w1,factorial_inputs as fi
from cvgte.geometry import scene_scale
from cvgte.reconstruction import JointPi3X,voxel_merge
from geometry_optimized import correspondence_filter
from geometry_optimized import rasterize_depth
from cvgte.w3_candidate_study import input_mask
from experiments.c0500_ray_v1 import common,model
import candidate_reuse as cand

def groups(dataset, sample_ids=None, selected_fold=None):
    assert dataset=='MVGT'
    from transformers import AutoModel
    inputs=Inputs();pi=GeometryPi3X();sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32).vision_model.eval().cuda()
    groups = read(OUT/'cohort.json')[dataset]
    if selected_fold is not None:
        if selected_fold not in groups: raise ValueError('Unknown MVGT fold: '+selected_fold)
        groups = {selected_fold: list(sample_ids) if sample_ids is not None else groups[selected_fold]}
    elif sample_ids is not None: raise ValueError('MVGT sample IDs require selected_fold')
    for fold,ids in groups.items():
        folder=common.OUT/'runs/MVGTi'/fold/'R7/seed42';cfg=read(folder/'config.json');net,_=model.build(cfg['spec'],42);net.load_state_dict(torch.load(folder/'best_loss.pt',map_location='cpu',weights_only=True)['state_dict']);net.cuda().eval()
        index={r['sample_id']:r for r in ds.rows_for(fold)};r0=w1.protocol(fold)['r0'];sigma=read(common.OUT/'inputs/MVGTi/ray_sigma.json')[fold]['sigma_deg']
        def run(sid,t):
            row=index[sid];p=inputs.read(row,t,mode='scope');eye=p['eye'];RT=p['RT'];S=scene_scale(eye,RT)
            with t.stage('pi3x_forward_alignment'):
                g=pi.infer(p['native'],p['Kn'],p['poses'])
            def cpu_work():
                started=time.perf_counter()
                valid=g['valid']&np.isfinite(g['points']).all(-1);keep=supported(g['points'],valid,p['Kn'],p['poses'])
                cloud=voxel_points(g['points'][keep],S*.002)
                if len(cloud)>50000:cloud=cloud[np.linspace(0,len(cloud)-1,50000,dtype=int)]
                d,dm=rasterize_depth(g['points'],valid,p['K'],p['poses'],448,448)
                a=dict(K=p['K'],RT=RT,image_hw=np.full((6,2),448,np.float32),depth_m=d,depth_valid=dm)
                geometry_ms=(time.perf_counter()-started)*1000
                started=time.perf_counter()
                head=np.array([i in p['ids'] for i in range(6)]);norms=np.linalg.norm(p['raw'],axis=1)
                direction,detail,_=w1.fuse_views(row['views'],p['raw']/norms[:,None],head,RT,eye,norms,r0)
                interval=np.array([.03*S,np.percentile(np.linalg.norm(cloud.astype(float)-eye,axis=1),95)],np.float32)
                pts,_,_=cand.ray_select(cloud,eye,direction,interval,S,sid,sigma);mask=input_mask(pts,a)
                cond=fi.head_condition(row,eye.astype(np.float32),direction,RT,detail)
                return a,cond,pts,mask,direction,geometry_ms,(time.perf_counter()-started)*1000
            with t.stage('geometry_candidates_siglip_overlap'):
                future=_CPU.submit(cpu_work)
                sem=[]
                for im in p['sig']:
                    v=torch.from_numpy(im.copy()).float().permute(2,0,1)[None].cuda()/127.5-1
                    sem.append(sig(pixel_values=v,interpolate_pos_encoding=True).last_hidden_state.reshape(1,24,32,1152).permute(0,3,1,2).half().float())
                sem=torch.cat(sem)[None]
                a,cond,pts,mask,direction,geometry_ms,candidates_ms=future.result()
            with t.stage('input_transfer'):
                x=tensor(dict(a,**cond,scene_scale_m=np.float32(S),direction_world=np.asarray(direction,np.float32),query_xyz_m=pts.astype(np.float32),query_mask=mask));x['semantic']=sem
                if cfg['spec'].get('model')=='c6':x['ray_sigma_deg']=torch.tensor([sigma],device='cuda')
            with t.stage('scope_forward_decode'):result=net(x)
            return dict(_inputs=x,_prediction=result,real_views=6,candidates=len(pts),valid_candidates=int(mask.sum()),eye_method=p['eye_method'])
        yield fold,ids,run,dict(checkpoint=str(folder/'best_loss.pt'),depth='fresh six-view Pi3X; raw calibration units',eye='fresh RetinaFace + geometric consensus, head box fallback',features='fresh SigLIP2 six views sequential')
        del net
