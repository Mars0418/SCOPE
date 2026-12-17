import sys,numpy as np,cv2,torch
from bench import ROOT,OUT,read,tensor
from cvgte.adapters import GaTDirection
from cvgte import w_series as w1,factorial_inputs as fi
from cvgte.geometry import scene_scale
from cvgte.w7_inputs import local_frame
from cvgte.w3_candidate_study import input_mask
from experiments.c0500_ray_v1 import common,egobody as ego,model
import candidate_reuse as cand
from fast_geometry_roi import UndistortMaps,raster_geometry,clouds
from head_roi import head_image,gat_input
_MAPS=UndistortMaps()

def groups(dataset, sample_ids=None, selected_fold=None):
    assert dataset=='EgoBody'
    if selected_fold not in (None,'wearer10'): raise ValueError('EgoBody fold must be wearer10')
    selected_ids=list(sample_ids) if sample_ids is not None else read(OUT/'cohort.json')[dataset]['wearer10']
    sys.path.insert(0,str(ROOT/'outputs/selfmvgte_gfie_pseudo_v2'))
    from source.sources import ego_source
    from transformers import AutoModel
    rawrows={r['sample_id']:r for r in ego_source('test', sample_ids=set(selected_ids))};index={r['sample_id']:r for r in ego.rows()}
    gat=GaTDirection(ROOT);sig=AutoModel.from_pretrained(ROOT/'models/siglip2-so400m-patch16-512',torch_dtype=torch.float32).vision_model.eval().cuda()
    folder=ROOT/'outputs/training_p0_20261110/ego/runs/seed42';cfg=read(folder/'config.json');net,_=model.build(cfg['spec'],42);net.load_state_dict(torch.load(folder/'best_loss.pt',map_location='cpu',weights_only=True)['state_dict']);net.cuda().eval()
    r0=read(ego.G/'r0.json')['r0'];sigma=read(ego.G/'ray_sigma.json')['sigma_deg']
    def run(sid,t):
        row=index[sid];r=rawrows[sid];eye=np.asarray(r['eye_xyz_m'],float)*100
        with t.stage('raw_rgb_read_undistort'):
            full={};small={};p=dict(K=np.tile(np.eye(3,dtype=np.float32),(6,1,1)),RT=np.tile(np.c_[np.eye(3),np.zeros(3)].astype(np.float32),(6,1,1)),image_hw=np.tile([1080,1920],(6,1)).astype(np.float32),view_mask=np.zeros(6,bool),head_valid=np.zeros(6,bool),head_bbox_norm=np.zeros((6,4),np.float32))
            for v in r['views']:
                j=v['slot'];rgb=cv2.cvtColor(cv2.imread(v['rgb_path']),cv2.COLOR_BGR2RGB);k=np.asarray(v['K'],float);dist=np.asarray(v['distortion'],float)
                full[j]=head_image(_MAPS,gat,rgb,k,dist,v['head_box'] if v['head_valid'] else None);sk=k.copy();sk[0]*=512/1920;sk[1]*=384/1080
                small[j]=_MAPS.apply(cv2.resize(rgb,(512,384),interpolation=cv2.INTER_AREA),sk,dist,sk)
                p['K'][j]=k;p['RT'][j]=np.asarray(v['RT'],np.float32);p['RT'][j,:,3]*=100;p['view_mask'][j]=True;p['head_valid'][j]=v['head_valid']
                if v['head_valid']:p['head_bbox_norm'][j]=np.asarray(v['head_box'])/[1920,1080,1920,1080]
            views=ego.views6(row,p);RT=ego.RT6(p);S=scene_scale(eye,p['RT'][p['view_mask']])
        with t.stage('gat_preprocess_forward_fusion'):
            ids=np.flatnonzero(p['head_valid']);inp=torch.stack([gat_input(gat,full[j],views[j]['head_bbox_xyxy']) for j in ids]).cuda()
            raw=gat.model(inp)['gaze'][:,0].float().cpu().numpy();norms=np.linalg.norm(raw,axis=1)
            direction,detail,_=w1.fuse_views(views,raw,p['head_valid'],RT,eye,norms,r0)
        with t.stage('siglip_preprocess_forward'):
            features=[]
            for j,im in small.items():
                v=torch.from_numpy(im.copy()).float().permute(2,0,1)[None].cuda()/127.5-1
                features.append((j,sig(pixel_values=v,interpolate_pos_encoding=True).last_hidden_state.reshape(1,24,32,1152).permute(0,3,1,2).half().float()))
            sem=torch.zeros((1,6,1152,24,32),device='cuda')
            for j,f in features:sem[:,j]=f
        with t.stage('raw_depth_read_backprojection'):
            cloud,sub=clouds(ego,row)
        with t.stage('depth_alignment_zbuffer'):
            a=raster_geometry(ego,row,p,cloud)
        with t.stage('candidate_generation_head_geometry'):
            interval=np.array([.03*S,np.percentile(np.linalg.norm(cloud-eye,axis=1),95)],np.float32)
            cond=fi.head_condition(dict(views=views),eye.astype(np.float32),direction,RT,detail);cond['local_frame']=local_frame(direction,RT[p['view_mask']])
            pool=cfg['spec']['pool'];law='rayleigh' if pool=='rayR' else 'half_normal'
            use_sigma=sigma
            if pool=='rayR':use_sigma=read(ego.G/'rayR_sigma.json')['sigma_deg']
            if pool=='rayR':pts,_,_=cand.ray_select(sub,eye,direction,interval,S,sid,use_sigma,law='rayleigh')
            else:pts,_,_=cand.ray_select(sub,eye,direction,interval,S,sid,use_sigma)
            mask=input_mask(pts,a)
        with t.stage('input_transfer'):
            x=tensor(dict(a,**cond,scene_scale_m=np.float32(S),direction_world=np.asarray(direction,np.float32),query_xyz_m=pts.astype(np.float32),query_mask=mask));x['semantic']=sem
            if cfg['spec'].get('model')=='c6':x['ray_sigma_deg']=torch.tensor([sigma],device='cuda')
        with t.stage('scope_forward_decode'):out=net(x)
        return dict(_inputs=x,_prediction=out,real_views=len(small),candidates=len(pts),valid_candidates=int(mask.sum()))
    yield 'wearer10',selected_ids,run,dict(checkpoint=str(folder/'best_loss.pt'),depth='raw Kinect all cameras, aligned and z-buffered afresh',features='fresh SigLIP2',initial_direction='fresh official GaT',eye='device pose annotation')
