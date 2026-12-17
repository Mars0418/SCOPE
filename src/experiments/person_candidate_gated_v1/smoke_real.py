"""Real-data integration smoke. Random network weights are NOT benchmark results."""
import argparse,json,time,hashlib,os,datetime,subprocess
from pathlib import Path
import numpy as np
import torch
from .model import PersonCandidateModel
from .adapter import adapt_fixture,adapt_labels
from .loss import joint_loss,decode
from .workflow import person_sha256
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')

def exercise(c,y,device):
    c={k:v.to(device) for k,v in c.items()};y={k:v.to(device) for k,v in y.items()}
    torch.manual_seed(42);m=PersonCandidateModel().to(device)
    # Actual production phase: initial encoder frozen; both refinement heads train.
    m.freeze_initial();opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4)
    before=m.inout_head[-1].weight.detach().clone()
    o=m(c);value,d=joint_loss(o,y,c);value.backward()
    assert torch.isfinite(value) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert not (o['m_vis'] & (o['occluded']|o['depth_unknown'])).any()
    assert not o['m_vis'][~c['view_mask']].any()
    assert torch.allclose(o['probabilities'].sum(-1),torch.ones(len(c['view_mask']),device=device))
    for name in ['global_mean','argmax','local_mean']:assert torch.isfinite(decode(o,c,name)).all()
    branches={name:sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
        for name,mod in [('interaction',m.blocks),('direction_head',m.refined_direction_head),('point_head',m.point_head),('inout_head',m.inout_head),('global_projection',m.global_appearance)]}
    assert branches['interaction']>0 and branches['direction_head']>0 and branches['point_head']>0
    if d['inout_views']:assert branches['inout_head']>0 and branches['global_projection']>0
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],5.,error_if_nonfinite=True);opt.step()
    with torch.no_grad():post=m(c);v2,_=joint_loss(post,y,c)
    assert torch.isfinite(v2)
    return dict(real_views=c['view_mask'].sum(1).tolist(),candidates=o['candidate_mask'].sum(1).tolist(),
        frame_pairs=int(o['m_frame'].sum()),visible_pairs=int(o['m_vis'].sum()),occluded_pairs=int(o['occluded'].sum()),
        unknown_depth_pairs=int(o['depth_unknown'].sum()),loss_terms={k:v for k,v in d.items() if k!='target_distribution'},
        post_step_loss=float(v2),finite_gradients=True,gradient_l1_by_branch=branches,
        inout_head_updated=not torch.equal(before,m.inout_head[-1].weight),optimizer_steps=1,three_decoders='finite')

def main(args):
    torch.set_num_threads(2);import cv2;cv2.setNumThreads(1)
    device=torch.device(args.device);results=[]
    from experiments.c0500_ray_v1.data import Dataset
    from experiments.c0500_ray_v1.common import VARIANTS
    for name,fold in [('MVGT','Lab'),('GFIE','official')]:
        start=time.time();ds=Dataset(name,fold,VARIANTS['R5'],'train');idx=ds.usable_indices()[:2]
        if len(idx)!=2:raise RuntimeError('Missing smoke samples')
        x,y,ids=ds.batch(idx,'cpu');c=adapt_fixture(x,[ds.rows[int(i)] for i in idx],name)
        if name=='GFIE':assert len(ds.rows)==59217
        r=exercise(c,adapt_labels(y),device)
        results.append(dict(dataset=name,sample_ids=ids,train_manifest_rows=len(ds.rows),seconds=time.time()-start,
            candidate_source='historical real R5 fixture; not newly trained initial direction',**r))
        print('SMOKE',json.dumps(results[-1]),flush=True)
    if args.egobody:
        from .egobody import examples,build_inputs,labels
        from .sampling import select_r5
        from cvgte.adapters import GaTDirection,asset_paths
        gat=GaTDirection(ROOT,device=str(device));egos,spec=examples()
        for row,vis in egos:
            start=time.time();c,cloud,interval,evidence=build_inputs(row,vis,gat)
            # Same deterministic random person model as exercise; direction is not GT.
            torch.manual_seed(42);proposal_model=PersonCandidateModel().to(device).eval()
            with torch.no_grad():d0=proposal_model.predict_initial({k:v.to(device) for k,v in c.items()})[1][0].cpu().numpy()
            result=select_r5(cloud,c['eye_xyz_cm'][0].numpy(),d0,interval,float(c['scene_scale_cm'][0]),row['sample_id'],
                sigma_deg=15.,direction_source_sha256=person_sha256(proposal_model))
            if not len(result['query_xyz_cm']):raise RuntimeError('R5 no hit in real smoke; explicit abstention')
            c.update(query_xyz_cm=torch.from_numpy(result['query_xyz_cm'])[None],query_mask=torch.from_numpy(result['query_mask'])[None],
                proposal_direction_world=torch.from_numpy(result['proposal_direction_world'])[None])
            del proposal_model,cloud
            r=exercise(c,labels(row,vis),device)
            evidence.update(gat_checkpoint=str(asset_paths(ROOT,['gat'])['gat']),r5_provenance=result['provenance'],
                sigma_note='15 degrees is a smoke-only fixed value; no training-set fit or trained initial checkpoint yet')
            results.append(dict(dataset='EgoBody',sample_ids=[row['sample_id']],seconds=time.time()-start,input_evidence=evidence,**r))
            print('SMOKE',json.dumps(results[-1]),flush=True)
    directory=Path(__file__).parent
    report=dict(status='passed',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),device=str(device),
        job_id=os.environ.get('SLURM_JOB_ID'),node=os.environ.get('SLURMD_NODENAME'),physical_gpu_ids=os.environ.get('SLURM_JOB_GPUS'),
        real_fixtures=results,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.py')},
        formal_training_submitted=False,meaning='real input -> forward -> radian/KL/BCE -> backward -> optimizer step; random model, not accuracy evaluation')
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('SMOKE_COMPLETE',str(dest),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--egobody',action='store_true')
    p.add_argument('--output',default=str(ROOT/'outputs/person_candidate_gated_v1/verification/real_smoke_radian_inout.json'))
    main(p.parse_args())
