"""Input reconstruction: RGB and head boxes only; no gaze labels."""
import argparse,time,traceback
from support import *
import cv2,torch
import torch.nn.functional as F
from torchvision import transforms
from transformers import RTDetrForObjectDetection
from mvn.models import pose_hrnet
from mvn.utils.cfg import config,update_config
from mvn.utils.img import get_affine_transform
from utils.transformations import get_bb
from mvn.datasets.gfie import normalize_screen_coordinates
T=transforms.functional

def load_models():
    update_config(str(OFFICIAL/'config/gfie.yaml'))
    detector,info=RTDetrForObjectDetection.from_pretrained(str(WEIGHT/'rtdetr_r50vd'),local_files_only=True,output_loading_info=True)
    assert not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys'],info
    assert sha(WEIGHT/'rtdetr_r50vd/model.safetensors')=='5263d5521eff3e356f6cd8a371fd5dfb891725beda5f713674f79669115cdc64'
    pose=pose_hrnet.get_pose_net(config.model.backbone)
    st=torch.load(WEIGHT/'pose_hrnet_w32_256x192.pth',map_location='cpu',weights_only=True)
    extra=sorted(set(st)-set(pose.state_dict()))
    assert extra==['final_layer.bias','final_layer.weight'],extra
    pose.load_state_dict({k:v for k,v in st.items() if k not in extra},strict=True)
    atomic(OUT/'preprocess_model_loading.json',dict(rtdetr_loading=info,rtdetr_queries=detector.config.num_queries,labels=detector.config.id2label,hrnet_unused_backbone_keys=extra))
    person=[int(k) for k,v in detector.config.id2label.items() if v=='person'];assert len(person)==1
    return detector.cuda().eval(),pose.cuda().eval(),st['final_layer.weight'].cuda(),st['final_layer.bias'].cuda(),person[0]

def build(row,detector,pose,fw,fb,person):
    image=cv2.imread(row['image'])
    if image is None:raise ValueError('image_decode_failed')
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);h,w=image.shape[:2]
    full=T.resize(T.to_tensor(image),[640,640]).unsqueeze(0).cuda()
    result=detector(full)
    emb=result.last_hidden_state[0].cpu().numpy().astype(np.float32)
    b=result.pred_boxes[0].cpu().numpy();scores=result.logits[0,:,person].sigmoid().cpu().numpy()
    boxes=np.concatenate((b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2),1)*[w,h,w,h]
    head=np.array(row['head_bbox']);hc=(head[:2]+head[2:])/2
    ha=np.prod(head[2:]-head[:2]);assert ha>0
    contain=((boxes[:,:2]<=hc)&(boxes[:,2:]>=hc)).all(1)
    cover=np.prod(np.maximum(0,np.minimum(boxes[:,2:],head[2:])-np.maximum(boxes[:,:2],head[:2])),1)/ha
    match=contain&(cover>=.5);mode='head_center_and_half_coverage'
    if not match.any():match=contain;mode='head_center_only'
    if not match.any():raise ValueError('no_person_box_contains_head_center')
    candidates=np.flatnonzero(match);idx=int(candidates[np.argmax(scores[candidates])])
    pb=boxes[idx];bw,bh=pb[2:]-pb[:2]
    if bw<1 or bh<1:raise ValueError('degenerate_person_box')
    center=(pb[:2]+pb[2:])/2;bw=max(bw,bh*192/256);bh=bw*256/192
    scale=np.array([bw,bh])/200*1.25
    trans=get_affine_transform(center,scale,0,(192,256))
    pose_crop=cv2.warpAffine(image,trans,(192,256),flags=cv2.INTER_LINEAR)
    x=T.normalize(T.to_tensor(pose_crop),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).cuda()
    hm=F.conv2d(pose(x)[0],fw,fb)[0].cpu().numpy()
    assert hm.shape==(17,64,48),hm.shape
    heat_h,heat_w=hm.shape[-2:];arg=hm.reshape(17,-1).argmax(1)
    kp=np.stack([arg%heat_w,arg//heat_w],1).astype(np.float32);conf=hm.reshape(17,-1).max(1)
    for j,(px,py) in enumerate(kp.astype(int)):
        if 1<px<heat_w-1 and 1<py<heat_h-1:
            kp[j]+=.25*np.sign([hm[j,py,px+1]-hm[j,py,px-1],hm[j,py+1,px]-hm[j,py-1,px]])
    inv=get_affine_transform(center,scale,0,(heat_w,heat_h),inv=1)
    coco=np.c_[kp,np.ones(17)]@inv.T
    p=np.empty((19,2),np.float32);p[0]=(coco[5]+coco[6])/2;p[1]=coco[0];p[2]=(coco[11]+coco[12])/2
    p[3:]=coco[[5,7,9,11,13,15,6,8,10,12,14,16,1,3,2,4]]
    box=get_bb(p,image.shape[:2])[0].astype(np.float32)
    ch=(box[3]-box[1])*1.5;cw=ch*192/256;c=(box[:2]+box[2:])/2
    raw=np.array([int(c[0]-cw/2),int(c[1]-ch/2),int(c[0]+cw/2),int(c[1]+ch/2)])
    clipped=raw.copy();clipped[[0,2]]=np.clip(raw[[0,2]],0,w);clipped[[1,3]]=np.clip(raw[[1,3]],0,h)
    x0,y0,x1,y1=clipped
    if x1<=x0 or y1<=y0:raise ValueError('degenerate_gazed_crop')
    crop=cv2.resize(image[y0:y1,x0:x1],(192,256))
    pc=(p-[x0,y0])*[192/(x1-x0),256/(y1-y0)]
    p20=np.concatenate([p,((p[15]+p[17])/2)[None]],0)
    pc20=np.concatenate([pc,((pc[15]+pc[17])/2)[None]],0).astype(np.float32)
    pnorm=normalize_screen_coordinates(p20,1920,1080).astype(np.float32)
    values=dict(crop=crop,pose2d=pnorm,pose_crop=pc20,embedding=emb,box=box,pose_pixels=p,coco17=coco.astype(np.float32),pose_conf=conf)
    for v in values.values():
        if not np.isfinite(v).all():raise ValueError('nonfinite_input')
    f=path_for(row);f.parent.mkdir(exist_ok=True);tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as stream:np.savez(stream,**values)
    tmp.replace(f)
    return dict(sample_id=row['sample_id'],scene=row['scene'],status='ok',input_file=str(f),sha256=sha(f),image_shape=[h,w],
        detector_query=idx,person_score=float(scores[idx]),low_confidence=bool(scores[idx]<.25),head_match=mode,head_coverage=float(cover[idx]),
        person_box=pb.tolist(),pose_affine=trans.tolist(),pose_heatmap_inverse=inv.tolist(),
        gaze_box=box.tolist(),crop_raw=raw.tolist(),crop_actual=clipped.tolist(),crop_clipped=bool(np.any(raw!=clipped)),
        keypoint_confidence=conf.tolist(),keypoints_outside_crop=int(((pc<0)|(pc>[192,256])).any(1).sum()),embedding_shape=list(emb.shape))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    runtime('prepare_smoke' if a.smoke else 'prepare');torch.set_num_threads(2);cv2.setNumThreads(2)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    rows=readl(OUT/'input_manifest.jsonl')
    if a.smoke:
        seen=set();rows=[r for r in rows if not (r['scene'] in seen or seen.add(r['scene']))]
    models=load_models();out=OUT/('prepare_smoke.jsonl' if a.smoke else 'prepare_audit.jsonl');start=time.time();ledger=[]
    with torch.inference_mode(),out.open('w') as log:
        for i,row in enumerate(rows):
            try:record=build(row,*models)
            except Exception as e:record=dict(sample_id=row['sample_id'],scene=row['scene'],status='failed',reason=type(e).__name__+': '+str(e),traceback=traceback.format_exc())
            ledger.append(record);log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
            if a.smoke or (i+1)%100==0:print('PREPARE',i+1,len(rows),'ok',sum(r['status']=='ok' for r in ledger),'seconds',round(time.time()-start,1),flush=True)
    result=dict(total=len(rows),ok=sum(r['status']=='ok' for r in ledger),failed=sum(r['status']!='ok' for r in ledger),elapsed_seconds=time.time()-start,
        protocol_sha256=sha(OUT/'protocol.json'),manifest_sha256=sha(OUT/'input_manifest.jsonl'),script_sha256=sha(Path(__file__)),
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=os.environ.get('SLURM_JOB_ID'))
    atomic(OUT/('prepare_smoke_summary.json' if a.smoke else 'prepare_summary.json'),result)
    print('PREPARE_COMPLETE',json.dumps(result),flush=True)
    if a.smoke and result['failed']:raise RuntimeError('Smoke input failure; inspect before full run')
if __name__=='__main__':main()
