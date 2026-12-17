"""Reconstructed Gaze-LLE + GaT-token teacher; source datasets only."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from .common import ROOT,OUT,atomic,digest,rows,cache_path

sys.path.insert(0,str(ROOT/'src/vendor/gazelle'))
from gazelle.model import GazeLLE
from gazelle import utils

TD=OUT/'teacher'
TEACHER_POLICY=dict(
    seed=42,backbone='DINOv2 ViT-L frozen',input_size=448,output_size=448,token_dim=256,transformer_layers=3,
    token_order=['inout','GaT direction','1024 scene tokens'],direction_mlp=[3,256,256],
    head_prompt='original head mask embedding',decoder_initialization='random original Gaze-LLE initialization plus random GaT MLP',
    stage1=dict(dataset='GazeFollow train, all labeled in/out',epochs=15,optimizer='Adam',initial_lr=1e-3,lr_schedule='cosine to 1e-7'),
    stage2=dict(dataset='GazeFollow train + every VideoAttentionTarget train frame',epochs=8,optimizer='Adam',lr=1e-5),
    effective_batch=60,microbatch=4,augmentation='original Gaze-LLE random crop/flip/head-box jitter; GaT recomputed on augmented head crop',
    target='original Gaze-LLE Gaussian64 sigma3, bilinearly upsampled448; heatmap BCE on in-frame + in/out BCE on all labeled people',
    selection='last epoch23, fixed source-only protocol; no MVGT GT and no source test for training/selection',
    mvgt_direction='equal multi-view GaT converted back into per-view GaT basis; no reliability weighting',
    unspecified_in_paper=['MLP hidden width','initialization','augmentation and target heatmap smoothing','source sampling and LR scheduler','source checkpoint selection'],
    official_author_weights=False)

def frozen_protocol():
    TD.mkdir(exist_ok=True)
    p=dict(policy=TEACHER_POLICY,sources={n:digest(Path(__file__).parent/n) for n in ['teacher.py','common.py','prepare.py']},
           vendor={n:digest(ROOT/'src/vendor/gazelle'/n) for n in ['gazelle/model.py','gazelle/utils.py']},
           assets=json.loads((ROOT/'outputs/assets/manifest.json').read_text())['assets'])
    # Manifest contains only public weight paths/checksums, never credentials.
    path=TD/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p,'teacher_source_changed'
    else:atomic(path,p)
    return digest(path)

class TokenTeacher(GazeLLE):
    def __init__(self,backbone):
        super().__init__(backbone,inout=True,out_size=(448,448))
        self.direction_mlp=nn.Sequential(nn.Linear(3,256),nn.ReLU(),nn.Linear(256,256))
        self.backbone.requires_grad_(False).eval()

    def features(self,features,bboxes,directions):
        x=self.linear(features)+self.pos_embed
        masks=torch.cat(self.get_input_head_maps([[b] for b in bboxes]),0).to(x.device)
        x=x+masks[:,None]*self.head_token.weight[...,None,None]
        x=x.flatten(2).transpose(1,2)
        token=self.direction_mlp(directions.float())[:,None]
        tokens=torch.cat([self.inout_token.weight[None].expand(len(x),-1,-1),token,x],1)
        tokens=self.transformer(tokens)
        inside=self.inout_head(tokens[:,0]).squeeze(-1)
        scene=tokens[:,2:].transpose(1,2).reshape(len(x),256,32,32)
        heat=F.interpolate(self.heatmap_head(scene),size=(448,448),mode='bilinear',align_corners=False).squeeze(1)
        return heat,inside

    def forward(self,images,bboxes,directions):
        self.backbone.eval()
        with torch.no_grad():features=self.backbone(images)
        return self.features(features,bboxes,directions)

def networks():
    from cvgte.adapters import OriginalGazelle,GaTDirection
    original=OriginalGazelle(ROOT)
    backbone=original.model.backbone;transform=original.transform
    del original
    model=TokenTeacher(backbone).cuda()
    gat=GaTDirection(ROOT)
    return model,transform,gat

class SourceDataset(torch.utils.data.Dataset):
    def __init__(self,phase,transform,gat_transform):
        self.entries=[];self.transform=transform;self.gat_transform=gat_transform;self.epoch=0
        for name in (['gf'] if phase=='gf' else ['gf','vat']):
            info=json.loads((ROOT/f'data/selfmvgte_teacher/{name}/ready.json').read_text());root=Path(info['data_root'])
            records=json.loads((root/'train_preprocessed.json').read_text())
            if name=='vat':records=[f for sequence in records for f in sequence['frames']]
            for frame in records:
                for head in frame['heads']:
                    if head['inout'] not in [0,1]:continue
                    self.entries.append((str(root/frame['path']),head,name))

    def __len__(self):return len(self.entries)

    def __getitem__(self,index):
        path,head,name=self.entries[index];head=copy.deepcopy(head)
        # Same augmentation for a given epoch/sample even after a mid-epoch resume.
        seed=int.from_bytes(hashlib.sha256(f'42:{self.epoch}:{index}'.encode()).digest()[:4],'little')
        np.random.seed(seed);random.seed(seed)
        image=Image.open(path).convert('RGB');bbox=head['bbox'];gx=head['gazex'];gy=head['gazey'];inside=head['inout']
        if np.random.sample()<=.5:image,bbox,gx,gy=utils.random_crop(image,bbox,gx,gy,inside)
        if np.random.sample()<=.5:image,bbox,gx,gy=utils.horiz_flip(image,bbox,gx,gy,inside)
        if np.random.sample()<=.5:bbox=utils.random_bbox_jitter(image,bbox)
        w,h=image.size;bn=[bbox[0]/w,bbox[1]/h,bbox[2]/w,bbox[3]/h]
        heat=utils.get_heatmap(gx[0]/w,gy[0]/h,64,64) if inside else torch.zeros(64,64)
        crop=self.gat_transform({'images':[np.array(image,copy=True)],'head_bbox':[bbox]})['images']
        return self.transform(image),torch.tensor(bn,dtype=torch.float32),crop,heat,torch.tensor(float(inside))

def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)

def decoder_state(model):return {k:v for k,v in model.state_dict().items() if not k.startswith('backbone.')}

def load_decoder(model,state):
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all(k.startswith('backbone.') for k in missing)

def rng_state():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),numpy=np.random.get_state(),python=random.getstate())

def restore_rng(a):
    torch.set_rng_state(a['cpu']);torch.cuda.set_rng_state_all(a['cuda']);np.random.set_state(a['numpy']);random.setstate(a['python'])

def train(phase,epoch):
    protocol=frozen_protocol();torch.set_num_threads(2)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model,transform,gat=networks()
    assert (phase=='gf' and 1<=epoch<=15) or (phase=='mixed' and 1<=epoch<=8)
    dataset=SourceDataset(phase,transform,gat.transform);dataset.epoch=epoch+(0 if phase=='gf' else 15)
    result_path=TD/f'{phase}_epoch{epoch:02d}.json'
    if result_path.exists():return
    last=TD/'last.pt';optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3 if phase=='gf' else 1e-5)
    order=np.random.default_rng(42+dataset.epoch).permutation(len(dataset))
    start_group=0;total_heat=total_inout=0.;seen=0;elapsed=0.
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['protocol_sha256']==protocol
        load_decoder(model,ck['state_dict'])
        same=ck['phase']==phase and ck['epoch']==epoch
        previous=(phase=='gf' and ck['phase']=='gf' and ck['epoch']==epoch-1) or (phase=='mixed' and epoch==1 and ck['phase']=='gf' and ck['epoch']==15) or (phase=='mixed' and ck['phase']=='mixed' and ck['epoch']==epoch-1)
        assert same or (previous and ck['complete']),('wrong_teacher_checkpoint',phase,epoch,ck['phase'],ck['epoch'])
        if ck['phase']==phase:optimizer.load_state_dict(ck['optimizer'])
        if same:
            start_group=ck['next_group'];total_heat=ck['heat_sum'];total_inout=ck['inout_sum'];seen=ck['seen'];elapsed=ck['seconds']
            assert ck['order_sha256']==hashlib.sha256(order.tobytes()).hexdigest()
        restore_rng(ck['rng']);del ck
    else:assert phase=='gf' and epoch==1,'teacher_previous_phase_missing'
    lr=1e-7+.5*(1e-3-1e-7)*(1+math.cos(math.pi*(epoch-1)/15)) if phase=='gf' else 1e-5
    for group in optimizer.param_groups:group['lr']=lr
    batches=[order[i:i+60].tolist() for i in range(start_group*60,len(order),60)]
    loader=torch.utils.data.DataLoader(dataset,batch_sampler=batches,num_workers=4,pin_memory=True,
                                      generator=torch.Generator().manual_seed(42+dataset.epoch))
    model.train();model.backbone.eval();gat.model.eval();started=time.time()
    count_groups=math.ceil(len(order)/60)
    def checkpoint(next_group,complete=False):
        save(last,dict(state_dict=decoder_state(model),optimizer=optimizer.state_dict(),phase=phase,epoch=epoch,
            next_group=next_group,complete=complete,heat_sum=total_heat,inout_sum=total_inout,seen=seen,
            seconds=elapsed+time.time()-started,rng=rng_state(),protocol_sha256=protocol,
            order_sha256=hashlib.sha256(order.tobytes()).hexdigest()))
    for group_index,batch in enumerate(loader,start=start_group):
        images,boxes,crops,heat,inside=batch
        total_inside=max(1,int(inside.sum()));n=len(inside)
        optimizer.zero_grad(set_to_none=True);group_heat=group_inout=0.
        for offset in range(0,n,4):
            sl=slice(offset,offset+4);im=images[sl].cuda(non_blocking=True);crop=crops[sl].cuda(non_blocking=True)
            label=inside[sl].cuda(non_blocking=True);target=F.interpolate(heat[sl,None].cuda(),size=(448,448),mode='bilinear',align_corners=False).squeeze(1)
            with torch.no_grad():direction=F.normalize(gat.model(crop)['gaze'][:,0],dim=-1)
            pred,prob=model(im,boxes[sl].tolist(),direction)
            per_heat=F.binary_cross_entropy(pred,target,reduction='none').mean((-2,-1))
            h=(per_heat*label).sum()/total_inside
            b=F.binary_cross_entropy(prob,label,reduction='sum')/n
            value=h+b;assert torch.isfinite(value),'teacher_nonfinite_loss'
            value.backward();group_heat+=float(h.detach());group_inout+=float(b.detach())
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),'teacher_nonfinite_gradient'
        optimizer.step();seen+=n;total_heat+=group_heat*n;total_inout+=group_inout*n
        if (group_index+1)%20==0 or group_index==start_group:
            progress=dict(phase=phase,epoch=epoch,group=group_index+1,groups=count_groups,samples=seen,lr=lr,
                          heatmap_bce=total_heat/seen,inout_bce=total_inout/seen,seconds=elapsed+time.time()-started)
            atomic(TD/'progress.json',progress);print('TEACHER_TRAIN',json.dumps(progress),flush=True)
        if (group_index+1)%100==0:checkpoint(group_index+1)
    checkpoint(count_groups,True)
    result=dict(status='complete',phase=phase,epoch=epoch,samples=seen,heatmap_bce=total_heat/max(1,seen),
                inout_bce=total_inout/max(1,seen),seconds=elapsed+time.time()-started,protocol_sha256=protocol)
    atomic(result_path,result)
    if phase=='gf' and epoch==15:save(TD/'gf15.pt',dict(state_dict=decoder_state(model),protocol_sha256=protocol))
    if phase=='mixed' and epoch==8:save(TD/'final.pt',dict(state_dict=decoder_state(model),protocol_sha256=protocol))
    print('TEACHER_EPOCH_COMPLETE',json.dumps(result),flush=True)

def smoke():
    from cvgte.preprocess import canonical_camera,undistort_pixel
    from cvgte.adapters import GaTDirection
    import cv2
    torch.manual_seed(42);model,transform,gat=networks();model.train();model.backbone.eval()
    row=rows()[0];v=next(v for v in row['views'] if v['head_bbox_xyxy'] is not None)
    image=Image.open(v['image']).convert('RGB');bbox=v['head_bbox_xyxy'];w,h=image.size
    scene=transform(image)[None].cuda();boxes=[[bbox[0]/w,bbox[1]/h,bbox[2]/w,bbox[3]/h]]
    direction=gat.infer([image],[bbox])
    heat,inside=model(scene,boxes,direction)
    assert heat.shape==(1,448,448) and inside.shape==(1,)
    (heat.mean()+inside.mean()).backward()
    assert model.direction_mlp[0].weight.grad is not None and model.direction_mlp[0].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.backbone.parameters())
    model.eval()
    with torch.no_grad():
        a=model(scene,boxes,direction);b=model(scene,boxes,-direction)
    assert (a[0]-b[0]).abs().max()>1e-8,'direction_token_unused'
    # Check the real source loader, augmentation, effective batch backward in a
    # separate tiny probe once source GF is ready; no checkpoint is published.
    atomic(TD/'architecture_smoke.json',dict(status='passed',direction_token_gradient=True,backbone_frozen=True,
                                            output_shape=list(heat.shape),direction_effect=float((a[0]-b[0]).abs().max())))
    print('TEACHER_ARCHITECTURE_SMOKE_PASSED',flush=True)

def infer():
    from cvgte.preprocess import canonical_camera,undistort_pixel
    from .prepare import filter_pseudo
    protocol=frozen_protocol();model,_,gat=networks();del gat
    ck=torch.load(TD/'final.pt',map_location='cpu',weights_only=True);assert ck['protocol_sha256']==protocol
    load_decoder(model,ck['state_dict']);model.eval();records=[]
    with torch.no_grad():
        for row in rows():
            with np.load(cache_path(row)) as z:a={k:z[k] for k in z.files}
            boxes=[]
            for v in row['views']:
                box=v['head_bbox_xyxy']
                if box is None:boxes.append(None);continue
                x1,y1,x2,y2=box;corners=undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],v,canonical_camera(v,448))
                boxes.append(np.clip(np.r_[corners.min(0),corners.max(0)]/448,0,1).tolist())
            # Undo basis/extrinsic transform to obtain the common direction
            # in each camera's GaT convention, matching teacher training inputs.
            direction=np.einsum('cij,j->ci',a['RT'][:,:,:3],a['direction_world'])*np.array([-1.,-1.,1.])
            with np.load(row['feature_cache_path']) as f:feature=torch.from_numpy(f['semantic'].astype(np.float32)).cuda()
            heat,inside=model.features(feature,boxes,torch.from_numpy(direction.astype(np.float32)).cuda())
            peak=heat.flatten(1).argmax(-1);uv=torch.stack([(peak%448+.5)/448,(peak//448+.5)/448],-1).cpu().numpy()
            inside=inside.cpu().numpy();valid=filter_pseudo(a,uv,inside)
            records.append(dict(sample_id=row['sample_id'],pseudo_uv=uv.tolist(),pseudo_inout=inside.tolist(),
                                pseudo_location_valid=valid.tolist(),pseudo_inout_valid=a['head_available'].tolist()))
            if len(records)%100==0:print('TEACHER_PSEUDO',len(records),2150,flush=True)
    tmp=TD/'pseudo.jsonl.tmp';tmp.write_text(''.join(json.dumps(r)+'\n' for r in records));tmp.replace(TD/'pseudo.jsonl')
    atomic(TD/'pseudo_summary.json',dict(status='complete',samples=len(records),checkpoint_sha256=digest(TD/'final.pt'),
        teacher_protocol_sha256=protocol,pseudo_sha256=digest(TD/'pseudo.jsonl'),
        location_views=sum(sum(r['pseudo_location_valid']) for r in records)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','train','infer']);p.add_argument('--phase',choices=['gf','mixed']);p.add_argument('--epoch',type=int)
    a=p.parse_args();TD.mkdir(exist_ok=True);torch.set_num_threads(2)
    if a.stage=='smoke':smoke()
    elif a.stage=='train':train(a.phase,a.epoch)
    else:infer()
