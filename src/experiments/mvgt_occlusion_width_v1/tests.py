"""Visibility prior invariants and unmodified baseline compatibility."""
import torch
from cvgte.model_w7_person_view import PersonViewScorer
from cvgte.training import seed_everything
from cvgte.w_series import state_hash
from experiments.mvgt_occlusion_width_v1.model import OcclusionViewScorer,occlusion_log_prior


def run():
    x=dict(query_xyz_m=torch.tensor([[[.5,.5,1.],[1.,1.,2.],[0.,0.,0.]]]),
        query_mask=torch.tensor([[True,True,False]]),semantic=torch.ones(1,2,4,4,4),
        K=torch.eye(3)[None,None].repeat(1,2,1,1),
        RT=torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None].repeat(1,2,1,1),
        image_hw=torch.ones(1,2,2),head_valid=torch.ones(1,2,dtype=torch.bool),
        head_uv=torch.full((1,2,9,2),.5),head_point_valid=torch.ones(1,2,9,dtype=torch.bool),
        head_metadata=torch.zeros(1,2,10),local_frame=torch.eye(3)[None],
        eye_xyz=torch.zeros(1,3),scene_scale_m=torch.ones(1),
        depth_m=torch.tensor([.5,2.5])[None,:,None,None].expand(1,2,4,4).clone(),
        depth_valid=torch.ones(1,2,4,4,dtype=torch.bool))
    seed_everything(42);parent=PersonViewScorer(semantic_dim=4,dimension=8,heads=4)
    seed_everything(42);off=OcclusionViewScorer(semantic_dim=4,dimension=8,heads=4)
    seed_everything(42);on=OcclusionViewScorer(semantic_dim=4,dimension=8,heads=4,occlusion=True)
    assert state_hash(parent)==state_hash(off)==state_hash(on)
    with torch.no_grad():
        a=parent(x);b=off(x)
        for key in ['probabilities','inout_probability','gaze_xyz_m','view_attention']:
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        poison=dict(x,depth_m=torch.full_like(x['depth_m'],float('nan')))
        torch.testing.assert_close(off(poison)['probabilities'],b['probabilities'],rtol=0,atol=0)
        # Equal attention logits isolate the visibility prior from learned scores.
        for parameter in on.parameters():parameter.zero_()
        c=on(x)
        assert c['view_attention'][0,1,0]>c['view_attention'][0,0,0]
        assert c['view_attention'][0,1,1]>c['view_attention'][0,1,0]
        assert (c['probabilities'][~x['query_mask']]==0).all()
        torch.testing.assert_close(c['probabilities'].sum(-1),torch.ones(1))
        uv=c['uv'];z=torch.tensor([[[1.,2.,0.],[1.,2.,0.]]])
        prior=occlusion_log_prior(x,uv,z)
        expected=torch.nn.functional.logsigmoid((torch.tensor([.5,2.5])[None,:,None]-z+.05)/.15)
        torch.testing.assert_close(prior[:,:,:2],expected[:,:,:2])
        missing=dict(x,depth_valid=torch.zeros_like(x['depth_valid']))
        assert (occlusion_log_prior(missing,uv,z)==0).all()
        assert (occlusion_log_prior(poison,uv,z)==0).all()
        torch.testing.assert_close(on(missing)['view_attention'][0,:,:2],torch.full((2,2),.5))
        invalid=dict(x,query_mask=torch.zeros_like(x['query_mask']))
        try:on(invalid)
        except ValueError:pass
        else:raise AssertionError('Empty candidate pool accepted')
    print('OCCLUSION_WIDTH_INVARIANTS_PASSED',flush=True)


if __name__=='__main__':run()
