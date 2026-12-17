"""Check the new teacher-to-cached-MVGT inference bridge, without gaze GT."""
import json
import numpy as np
import torch

from experiments.selfmvgte_paper_v2.common import atomic,digest
from experiments.selfmvgte_paper_v2 import teacher as old
from cvgte.preprocess import canonical_camera,undistort_pixel
from . import mixed_teacher as mixed,loso_inputs as inputs,teacher_pseudo
from .loso_protocol import prohibit_gaze_GT


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    with prohibit_gaze_GT():
        inputs.verify()
        model,_,gat=mixed.build('T02');del gat
        ck=torch.load(mixed.parallel.probe.OUT/'T02/last.pt',map_location='cpu',weights_only=False)
        assert ck['complete'] and ck['epoch']==1
        old.load_decoder(model,ck['state_dict']);model.eval()
        reference=old.TokenTeacher(model.backbone).cuda().eval()
        old.load_decoder(reference,ck['state_dict']);del ck
        rows=inputs.all_rows()
        selected=[rows[0],min(rows,key=lambda r:sum(v['head_bbox_xyxy'] is not None for v in r['views']))]
        tests=[]
        for row in selected:
            a=inputs.geometry(row['sample_id']);boxes=[]
            for v in row['views']:
                box=v['head_bbox_xyxy']
                if box is None:boxes.append(None);continue
                x1,y1,x2,y2=box
                corners=undistort_pixel([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],v,canonical_camera(v,448))
                boxes.append(np.clip(np.r_[corners.min(0),corners.max(0)]/448,0,1).tolist())
            direction=np.einsum('cij,j->ci',a['RT'][:,:,:3],a['direction_world'])*np.array([-1.,-1.,1.])
            assert np.allclose(np.linalg.norm(direction,axis=-1),1,atol=1e-4)
            with np.load(row['feature_cache_path']) as z:features=torch.from_numpy(z['semantic'].astype(np.float32)).cuda()
            direction=torch.from_numpy(direction.astype(np.float32)).cuda()
            got=model.from_features(features,boxes,direction)
            expected=reference.features(features,boxes,direction)
            assert got[0].shape==(6,448,448) and got[1].shape==(6,)
            assert all(torch.isfinite(v).all() and (v>=0).all() and (v<=1).all() for v in got)
            errors=[float((x-y).abs().max()) for x,y in zip(got,expected)]
            assert max(errors)<1e-6,errors
            single=[model.from_features(features[i:i+1],[boxes[i]],direction[i:i+1]) for i in range(6)]
            for j in range(2):assert torch.allclose(got[j],torch.cat([v[j] for v in single]),atol=1e-5,rtol=1e-5)
            tests.append(dict(sample_id=row['sample_id'],head_visible=sum(b is not None for b in boxes),
                independent_forward_max_abs_error=errors,single_view_and_batched_equal=True))
        assert any(t['head_visible']<6 for t in tests)
        result=dict(status='passed',scope='Inference bridge and numeric graph, not final teacher quality',tests=tests,
            teacher_pseudo_source_sha256=digest(teacher_pseudo.__file__),test_source_sha256=digest(__file__),
            model_sources=mixed.source_hashes(),checkpoint='immutable T02 epoch1 for graph check only',no_MVGT_GT_access=True)
        atomic(mixed.parallel.BASE/'inference_preflight.json',result)
        print('INFERENCE_PREFLIGHT',json.dumps(result),flush=True)


if __name__=='__main__':main()
