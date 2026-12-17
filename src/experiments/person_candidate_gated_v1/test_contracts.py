import copy
import unittest
import numpy as np
import torch
from .config import ModelConfig
from .model import PersonCandidateModel, correct_gat_vectors
from .loss import joint_loss, decode
from .sampling import select_r5, fit_ray_sigma

torch.set_num_threads(1)

def fixture():
    torch.manual_seed(22)
    b, v, n, c, h, w = 2, 3, 5, 8, 8, 8
    rt = torch.cat([torch.eye(3), torch.zeros(3, 1)], 1)[None, None].repeat(b, v, 1, 1)
    K = torch.tensor([[4.,0.,4.],[0.,4.,4.],[0.,0.,1.]])[None, None].repeat(b, v, 1, 1)
    pts = torch.tensor([[0.,0.,100.],[0.,0.,200.],[20.,0.,100.],[0.,20.,100.],[999.,999.,10.]])[None].repeat(b,1,1)
    return dict(semantic=torch.randn(b,v,c,h,w), K=K, RT=rt,
                image_hw=torch.full((b,v,2),8.), eye_xyz_cm=torch.zeros(b,3),
                scene_scale_cm=torch.full((b,),100.), view_mask=torch.tensor([[True,True,False],[True,False,False]]),
                head_uv=torch.full((b,v,9,2),.25), head_point_valid=torch.ones(b,v,9,dtype=torch.bool),
                head_valid=torch.ones(b,v,dtype=torch.bool), head_bbox_norm=torch.full((b,v,4),.25),
                gat_vector_world=torch.tensor([.2,.1,1.])[None,None].repeat(b,v,1),
                gat_valid=torch.ones(b,v,dtype=torch.bool),
                depth_cm=torch.full((b,v,h,w),100.), depth_valid=torch.ones(b,v,h,w,dtype=torch.bool),
                query_xyz_cm=pts, query_mask=torch.ones(b,n,dtype=torch.bool))

def model():
    torch.manual_seed(10)
    return PersonCandidateModel(ModelConfig(semantic_dim=8, appearance_dim=8, dimension=32, max_views=3))

class Contracts(unittest.TestCase):
    def test_hard_occlusion_and_unknown(self):
        c=fixture();m=model()
        c["depth_valid"][0,1]=False
        _,_,mask,_,d=m.encode_candidates(c)
        self.assertFalse(bool(d["appearance_mask"][:, :, 1].any()))  # behind surface
        self.assertTrue(bool(d["occluded"][:,0,1].all()))
        self.assertFalse(bool(d["appearance_mask"][0,1].any()))  # unknown
        self.assertTrue(bool(d["depth_unknown"][0,1,:4].all()))
        self.assertTrue(bool(mask[:,1].all()))  # keep candidate geometry

    def test_occluded_appearance_cannot_leak(self):
        c=fixture();m=model();c["depth_cm"].fill_(1.)
        a=m.encode_candidates(c)[0]
        cc=copy.deepcopy(c);cc["semantic"].normal_(100.,300.)
        b=m.encode_candidates(cc)[0]
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_padding_nan_invariance_and_single_view(self):
        c=fixture();m=model().eval();a=m(c)
        cc=copy.deepcopy(c);absent=~cc["view_mask"]
        for key in ["semantic","K","RT","head_bbox_norm","gat_vector_world","depth_cm"]:
            cc[key][absent]=float("nan")
        cc["head_uv"][absent]=float("nan")
        b=m(cc)
        for k in ["probabilities","initial_direction","refined_direction"]:
            torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
        self.assertTrue(torch.isfinite(b["gaze_xyz_cm"]).all())

    def test_no_w1_or_predicted_axis_dependency(self):
        c=fixture();m=model().eval();a=m(c)
        c["local_frame"]=torch.full((2,3,3),float("nan"))
        c["direction_world"]=torch.randn(2,3)*1000
        c["head_metadata"]=torch.full((2,3,10),float("nan"))
        b=m(c)
        torch.testing.assert_close(a["probabilities"],b["probabilities"],rtol=0,atol=0)

    def test_initial_does_not_read_candidates(self):
        c=fixture();m=model();a=m.predict_initial(c)[1]
        c.pop("query_xyz_cm");c.pop("query_mask")
        torch.testing.assert_close(a,m.predict_initial(c)[1],rtol=0,atol=0)

    def test_translation_consistency(self):
        c=fixture();m=model().eval();a=m(c);cc=copy.deepcopy(c)
        t=torch.tensor([25.,-13.,17.]);cc["eye_xyz_cm"]+=t;cc["query_xyz_cm"]+=t
        cc["RT"][...,3]-=torch.einsum("bvij,j->bvi",cc["RT"][...,:3],t)
        b=m(cc)
        torch.testing.assert_close(a["probabilities"],b["probabilities"],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(a["gaze_xyz_cm"]+t,b["gaze_xyz_cm"],rtol=1e-5,atol=1e-5)

    def test_joint_gradients_and_exact_loss_accounting(self):
        c=fixture();m=model();p=m(c)
        y=dict(target_xyz_cm=torch.tensor([[20.,0.,100.],[0.,20.,100.]]),target_valid=torch.ones(2,dtype=torch.bool))
        loss,detail=joint_loss(p,y,c);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.detach()),sum(detail[k]*w for k,w in detail["weights"].items()),places=5)
        for module in [m.person,m.blocks,m.refined_direction_head,m.point_head]:
            grads=[a.grad for a in module.parameters() if a.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads),0)
        self.assertFalse(detail["target_distribution"].requires_grad)

    def test_invalid_labels_and_candidates(self):
        c=fixture();m=model();c["query_mask"][:,4]=False;c["query_xyz_cm"][:,4]=float("nan")
        p=m(c)
        y=dict(target_xyz_cm=torch.full((2,3),float("nan")),target_valid=torch.zeros(2,dtype=torch.bool))
        loss,_=joint_loss(p,y,c)
        self.assertEqual(float(loss.detach()),0.)
        loss.backward()
        self.assertTrue(all(torch.isfinite(g.grad).all() for g in m.parameters() if g.grad is not None))
        torch.testing.assert_close(p["probabilities"].sum(-1),torch.ones(2))
        self.assertEqual(float(p["probabilities"][:,4].sum()),0.)

    def test_empty_candidates_abstain(self):
        c=fixture();c["query_mask"].zero_()
        with self.assertRaisesRegex(ValueError,"abstention"):
            model()(c)

    def test_sampler_direction_mismatch_is_rejected(self):
        c=fixture();m=model();c["proposal_direction_world"]=-m.predict_initial(c)[1].detach()
        with self.assertRaisesRegex(ValueError,"different initial"):
            m(c)

    def test_freeze_keeps_initial_stable_and_trains_refinement(self):
        c=fixture();m=model();m.freeze_initial()
        initial=m.predict_initial(c)[1].detach().clone();c["proposal_direction_world"]=initial
        p=m(c);y=dict(target_xyz_cm=torch.tensor([[20.,0.,100.],[0.,20.,100.]]),target_valid=torch.ones(2,dtype=torch.bool))
        loss,_=joint_loss(p,y,c);loss.backward()
        torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4).step()
        torch.testing.assert_close(initial,m.predict_initial(c)[1],rtol=0,atol=0)
        m(c)
        self.assertTrue(all(p.grad is None for p in m.person.parameters()))

    def test_correct_raw_preserves_magnitude(self):
        raw=torch.tensor([[[2.,3.,4.]]])
        rot=torch.tensor([[[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]]])
        rt=torch.cat([torch.eye(3),torch.zeros(3,1)],1)[None,None]
        got=correct_gat_vectors(raw,rot,rt)
        torch.testing.assert_close(got,torch.tensor([[[-3.,2.,4.]]]))
        torch.testing.assert_close(got.norm(dim=-1),raw.norm(dim=-1))

    def test_all_three_decoders_and_point_specific_gate(self):
        c=fixture();m=model();p=m(c)
        for name in ["global_mean","argmax","local_mean"]:
            self.assertTrue(torch.isfinite(decode(p,c,name)).all())
        torch.testing.assert_close(decode(p,c),p["gaze_xyz_cm"])
        x,g,mask,_,_=m.encode_candidates(c);h=m.predict_initial(c)[0]
        _,xx,_=m.blocks[0](h,x,g,mask)
        self.assertGreater(float(((xx-x)[:,0]-(xx-x)[:,1]).abs().sum().detach()),0.)

    def test_production_workflow_requires_frozen_matching_receipt(self):
        from .workflow import freeze_direction,refinement_step,validate_prepared_batch
        c=fixture();m=model();receipt=freeze_direction(m)
        receipt.update(status="ready",sampler="R5")
        c["proposal_direction_world"]=m.predict_initial(c)[1].detach().clone()
        opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4)
        y=dict(target_xyz_cm=torch.tensor([[20.,0.,100.],[0.,20.,100.]]),target_valid=torch.ones(2,dtype=torch.bool))
        p,detail=refinement_step(m,c,y,opt,receipt)
        self.assertTrue(np.isfinite(detail["total"]))
        wrong=dict(receipt,person_state_sha256="0"*64)
        with self.assertRaisesRegex(ValueError,"different initial encoder"):
            validate_prepared_batch(m,c,wrong)
        with self.assertRaisesRegex(ValueError,"must identify the R5"):
            validate_prepared_batch(m,c,dict(receipt,sampler="unknown"))

    def test_direction_pretraining_without_candidates(self):
        from .workflow import direction_step
        c=fixture();c.pop("query_xyz_cm");c.pop("query_mask")
        m=model();opt=torch.optim.Adam(m.person.parameters(),lr=1e-4)
        old=m.predict_initial(c)[1].detach().clone()
        y=dict(target_xyz_cm=torch.tensor([[20.,0.,100.],[0.,20.,100.]]),target_valid=torch.ones(2,dtype=torch.bool))
        result=direction_step(m,c,y,opt)
        self.assertEqual(result["supervised_samples"],2)
        self.assertFalse(torch.equal(old,m.predict_initial(c)[1]))
        m.freeze_initial()
        self.assertTrue(all(p.grad is None for p in m.person.parameters()))

    def test_r5_wrapper_parity_and_unit_guard(self):
        from experiments.c0500_ray_v1.candidates import ray_select
        rng=np.random.default_rng(1);cloud=np.c_[rng.uniform(-100,100,3000),rng.uniform(-100,100,3000),np.full(3000,100.)].astype(np.float32)
        eye=np.zeros(3);d=np.array([0.,0.,1.]);iv=np.array([1.,300.]);sha="a"*64
        expected,ids,_=ray_select(cloud,eye,d,iv,100.,"unit",15.,budget=30)
        actual=select_r5(cloud,eye,d,iv,100.,"unit",sigma_deg=15.,direction_source_sha256=sha,budget=30)
        np.testing.assert_array_equal(actual["query_xyz_cm"],expected)
        np.testing.assert_array_equal(actual["source_indices"],ids)
        with self.assertRaises(ValueError):
            fit_ray_sigma([d],[d],[eye],split="test")

if __name__ == "__main__":
    unittest.main()
