"""Freeze a source-selected replacement teacher, then infer MVGT pseudo labels.

No MVGT GT is loaded. A completed source GF+VAT teacher is mandatory. This
entry point writes new labels; original P and original-teacher labels survive.
"""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.selfmvgte_paper_v2.common import ROOT, atomic, digest
from experiments.selfmvgte_paper_v2 import teacher as old
from experiments.selfmvgte_paper_v2.prepare import filter_pseudo
from cvgte.preprocess import canonical_camera, undistort_pixel
from . import mixed_teacher as mixed
from . import loso_inputs as inputs
from .loso_protocol import prohibit_gaze_GT


@torch.inference_mode()
def run(variant, lr_mode):
    with prohibit_gaze_GT():
        check=json.loads((mixed.parallel.BASE/'inference_preflight.json').read_text())
        assert check['status']=='passed' and check['teacher_pseudo_source_sha256']==digest(__file__)
        assert check['model_sources']==mixed.source_hashes()
        inputs.verify(deep=True)
        source = mixed.BASE / variant / lr_mode
        complete = json.loads((source / 'status.json').read_text())
        assert complete['status'] == 'mixed_complete' and complete['epochs'] == 8
        assert complete['checkpoint_sha256'] == digest(source / 'best_loss.pt')
        assert complete['config_sha256'] == digest(source / 'config.json')
        ck = torch.load(source / 'best_loss.pt',map_location='cpu',weights_only=False)
        assert ck['config'] == json.loads((source / 'config.json').read_text())
        assert ck['config']['sources'] == mixed.source_hashes()
        assert ck['epoch'] == complete['selected_epoch']
        history = json.loads((source / 'history.json').read_text())
        assert len(history) == 8 and min(history,key=lambda r:r['validation']['selection_loss'])['epoch'] == ck['epoch']
        out = source / 'mvgt_pseudo'
        out.mkdir(parents=True,exist_ok=True)
        with (out / 'task.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            protocol = dict(variant=variant,lr_mode=lr_mode,teacher_checkpoint_sha256=complete['checkpoint_sha256'],
                teacher_config_sha256=complete['config_sha256'],source_selected_epoch=ck['epoch'],
                source_sha256=digest(__file__),filter_source_sha256=digest(__import__(filter_pseudo.__module__,fromlist=['x']).__file__),
                inference_preflight_sha256=digest(mixed.parallel.BASE/'inference_preflight.json'),
                input_prepared_sha256=digest(inputs.OUT/'prepared.json'),input_audit_sha256=digest(inputs.OUT/'audit.json'),
                direction='equal normalized multiview GaT, transformed back to each camera GaT basis',
                heatmap='resize network output to448 before argmax; pixel-centre UV convention',
                filter='head available, teacher inout>=.5, projected direction angular deviation<=30deg',
                label_access='No MVGT GT; actual prohibit_gaze_GT I/O guard active')
            if (out/'protocol.json').exists():
                assert json.loads((out/'protocol.json').read_text()) == protocol
            else: atomic(out/'protocol.json',protocol)
            if (out/'summary.json').exists():
                summary=json.loads((out/'summary.json').read_text())
                assert summary['protocol_sha256']==digest(out/'protocol.json')
                assert summary['pseudo_sha256']==digest(out/'pseudo.jsonl')
                print('ALREADY_COMPLETE',json.dumps(summary));return
            model,_,gat=mixed.build(variant);del gat
            old.load_decoder(model,ck['state_dict']);del ck;model.eval()
            records=[]
            input_hashes={r['sample_id']:r for r in json.loads((inputs.OUT/'audit.json').read_text())}
            for row in inputs.all_rows():
                sid=row['sample_id'];a=inputs.geometry(sid)
                assert digest(row['feature_cache_path'])==input_hashes[sid]['feature_sha256']
                boxes=[]
                for view in row['views']:
                    box=view['head_bbox_xyxy']
                    if box is None: boxes.append(None);continue
                    x1,y1,x2,y2=box
                    corners=undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],view,canonical_camera(view,448))
                    boxes.append(np.clip(np.r_[corners.min(0),corners.max(0)]/448,0,1).tolist())
                direction=np.einsum('cij,j->ci',a['RT'][:,:,:3],a['direction_world'])*np.array([-1.,-1.,1.])
                assert np.allclose(np.linalg.norm(direction,axis=-1),1,atol=1e-4)
                with np.load(row['feature_cache_path']) as feature_file:
                    feature=torch.from_numpy(feature_file['semantic'].astype(np.float32)).cuda()
                heat,inside=model.from_features(feature,boxes,torch.from_numpy(direction.astype(np.float32)).cuda())
                if heat.shape[-1] != 448:
                    heat=F.interpolate(heat[:,None],(448,448),mode='bilinear',align_corners=False).squeeze(1)
                assert torch.isfinite(heat).all() and torch.isfinite(inside).all()
                peak=heat.flatten(1).argmax(-1)
                uv=torch.stack([(peak%448+.5)/448,(peak//448+.5)/448],-1).cpu().numpy()
                probability=inside.cpu().numpy();valid=filter_pseudo(a,uv,probability)
                records.append(dict(sample_id=sid,pseudo_uv=uv.tolist(),pseudo_inout=probability.tolist(),
                    pseudo_location_valid=valid.tolist(),pseudo_inout_valid=a['head_available'].tolist()))
                if len(records)%100==0:print('NEW_TEACHER_PSEUDO',len(records),2150,flush=True)
            assert len(records)==2150 and len({r['sample_id'] for r in records})==2150
            temporary=out/'pseudo.jsonl.tmp';temporary.write_text(''.join(json.dumps(r)+'\n' for r in records));temporary.replace(out/'pseudo.jsonl')
            summary=dict(status='complete',samples=len(records),protocol_sha256=digest(out/'protocol.json'),
                checkpoint_sha256=complete['checkpoint_sha256'],pseudo_sha256=digest(out/'pseudo.jsonl'),
                location_views=sum(sum(r['pseudo_location_valid']) for r in records),
                inout_views=sum(sum(r['pseudo_inout_valid']) for r in records),no_MVGT_GT_access=True)
            atomic(out/'summary.json',summary);print('NEW_TEACHER_PSEUDO_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=['T01','T02'],required=True)
    p.add_argument('--lr-mode',choices=mixed.LR_OPTIONS,required=True)
    args=p.parse_args();torch.set_num_threads(2);run(args.variant,args.lr_mode)
