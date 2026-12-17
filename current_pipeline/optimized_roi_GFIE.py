import numpy as np,torch,cv2
from bench import ROOT,OUT,read,tensor
from head_roi import gat_input
from experiments.c0500_ray_v1 import common,model,gfie
import candidate_reuse as cand
from cvgte import w_series as w1,factorial_inputs as fi
from cvgte.w3_candidate_study import input_mask

def groups(dataset, sample_ids=None, selected_fold=None):
    assert dataset=='GFIE',dataset
    if selected_fold not in (None,'official'): raise ValueError('GFIE fold must be official')
    selected_ids=list(sample_ids) if sample_ids is not None else read(OUT/'cohort.json')[dataset]['official']
    from cvgte.adapters import GaTDirection
    from transformers import AutoModel
    gf=gfie.gf
    gat=GaTDirection(ROOT)
    sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32).vision_model.eval().cuda()
    folder=common.OUT/'runs/GFIE/official/R7/seed42';cfg=read(folder/'config.json')
    net,_=model.build(cfg['spec'],42);net.load_state_dict(torch.load(folder/'best_loss.pt',map_location='cpu',weights_only=True)['state_dict']);net.cuda().eval()
    rows={r['sample_id']:r for r in gfie.rows()};r0=read(gfie.G/'r0.json')['r0'];sigma=read(gfie.G/'ray_sigma.json')['sigma_deg']
    def run(sid,t):
        row=rows[sid]
        with t.stage('raw_rgb_depth_read'):
            rgb=cv2.cvtColor(cv2.imread(row['rgb']),cv2.COLOR_BGR2RGB);D=gfie.depth_raster(row)
        with t.stage('gat_preprocess_forward'):
            inp=gat_input(gat,rgb,row['head_bbox_xyxy'])
            raw=gat.model(inp[None].cuda())['gaze'][0,0].float().cpu().numpy().astype(float)
        with t.stage('siglip_preprocess_forward'):
            im=cv2.resize(rgb,(gf.SW,gf.SH),interpolation=cv2.INTER_AREA)
            v=torch.from_numpy(im).cuda().float().permute(2,0,1)[None]/255
            sem=sig(pixel_values=(v-.5)/.5,interpolate_pos_encoding=True).last_hidden_state.reshape(1,gf.SH//16,gf.SW//16,-1).permute(0,3,1,2).half().float()
        with t.stage('depth_geometry'):
            eye=np.asarray(row['eye_cm'],float);S=float(np.linalg.norm(eye));RT=gf.RT6();views=gf.views6(row)
            vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
            cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
            Dr=cv2.resize(D,(gf.RW,gf.RH),interpolation=cv2.INTER_NEAREST)
            a=dict(K=np.repeat(gf.KR[None],6,0).astype(np.float32),RT=RT,image_hw=np.tile([gf.RH,gf.RW],(6,1)).astype(np.float32),depth_m=np.zeros((6,gf.RH,gf.RW),np.float32))
            a['depth_m'][0]=Dr;a['depth_valid']=a['depth_m']>0
        with t.stage('direction_fusion_candidates'):
            direction,detail,_=w1.fuse_views(views,(raw/np.linalg.norm(raw))[None],np.array([True]+[False]*5),RT,eye,np.array([np.linalg.norm(raw)]),r0)
            interval=np.array([.03*S,np.percentile(np.linalg.norm(cloud-eye,axis=1),95)],np.float32)
            cond=fi.head_condition(dict(views=views),eye.astype(np.float32),direction,RT,detail)
            pts,_,_=cand.ray_select(cloud,eye,direction,interval,S,sid,sigma)
            mask=input_mask(pts,a)
        with t.stage('input_transfer'):
            x=tensor(dict(a,**cond,scene_scale_m=np.float32(S),direction_world=np.asarray(direction,np.float32),query_xyz_m=pts.astype(np.float32),query_mask=mask))
            x['semantic']=torch.cat([sem,torch.zeros((5,)+tuple(sem.shape[1:]),device='cuda')])[None]
            if cfg['spec'].get('model')=='c6':x['ray_sigma_deg']=torch.tensor([sigma],device='cuda')
        with t.stage('scope_forward_decode'):out=net(x)
        return dict(_inputs=x,_prediction=out,real_views=1,candidates=len(pts),valid_candidates=int(mask.sum()))
    yield 'official',selected_ids,run,dict(checkpoint=str(folder/'best_loss.pt'),depth='raw Kinect; no Pi3X needed',features='fresh FP32 SigLIP2 cast FP16 then FP32 like training',initial_direction='fresh official GaT',eye='provided annotation eye')
