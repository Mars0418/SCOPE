import copy
import unittest
import numpy as np
import torch
from .test_contracts import fixture,model
from .model import source_uv
from .loss import angular_radians,angular_degrees,joint_loss
from .sampling import ray_select_bounded

class Revision(unittest.TestCase):
    def test_radian_values_and_endpoint_gradients(self):
        p=torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,0.,0.],[1.,1e-7,0.],[-1.,1e-7,0.]],requires_grad=True)
        g=torch.tensor([[1.,0.,0.]]).expand_as(p)
        a=angular_radians(p,g)
        torch.testing.assert_close(a[:4],torch.tensor([0.,torch.pi/2,torch.pi,torch.pi/2]))
        a.sum().backward();self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(torch.isnan(angular_degrees(p,g)[3]))
        self.assertGreater(p.grad[4].abs().sum(),0)

    def test_frame_and_occlusion_are_different(self):
        c=fixture();o=model()(c)
        self.assertTrue(o['m_frame'][0,0,1]);self.assertFalse(o['m_vis'][0,0,1])
        self.assertTrue((o['visible_probability_mass']<=o['frame_probability_mass']+1e-7).all())
        self.assertTrue((o['inout_probability']<=o['inout_geometric_gate']+1e-7).all())
        self.assertTrue((o['inout_probability'][~c['view_mask']]==0).all())

    def test_only_bce_labels_train_new_branches(self):
        c=fixture();m=model();o=m(c)
        y=dict(target_xyz_cm=torch.full((2,3),float('nan')),target_valid=torch.zeros(2,dtype=torch.bool),
            inout=torch.tensor([[1.,0.,float('nan')],[1.,float('nan'),float('nan')]]),inout_valid=c['view_mask'])
        loss,d=joint_loss(o,y,c);loss.backward()
        self.assertEqual(d['supervised_3d_samples'],0);self.assertEqual(d['supervised_samples'],2);self.assertEqual(d['inout_views'],3)
        self.assertEqual(d['weights']['inout'],1)
        for mod in [m.inout_head,m.global_appearance,m.point_head]:
            grads=[p.grad for p in mod.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(x).all() for x in grads))
            self.assertGreater(sum(float(x.abs().sum()) for x in grads),0)

    def test_gfie_disabled_bce(self):
        c=fixture();m=model();o=m(c)
        y=dict(target_xyz_cm=torch.tensor([[0.,0.,100.],[20.,0.,100.]]),target_valid=torch.ones(2,dtype=torch.bool),
            inout=torch.ones_like(c['view_mask'],dtype=torch.float),inout_valid=torch.zeros_like(c['view_mask']))
        _,d=joint_loss(o,y,c);self.assertEqual(d['inout'],0);self.assertEqual(d['inout_views'],0)

    def test_gate_geometry_and_bce_extremes(self):
        c=fixture();m=model();h,_=m.predict_initial(c);o=m(c)
        middle=torch.tensor([[0.,0.,100.],[0.,0.,100.]])
        outside=torch.tensor([[300.,0.,100.],[300.,0.,100.]])
        a=m.predict_inout(c,h,o['probabilities'],middle,o)
        b=m.predict_inout(c,h,o['probabilities'],outside,o)
        self.assertTrue((a['inout_geometric_gate'][:,0]>b['inout_geometric_gate'][:,0]).all())
        for value in [-1000.,1000.]:
            m.inout_head[-1].bias.data.fill_(value);o=m(c)
            y=dict(target_xyz_cm=torch.zeros(2,3),target_valid=torch.zeros(2,dtype=torch.bool),
                inout=torch.ones_like(c['view_mask'],dtype=torch.float),inout_valid=c['view_mask'])
            loss,_=joint_loss(o,y,c);m.zero_grad();loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_distortion_matches_opencv_and_support_masks(self):
        import cv2
        c=fixture();c['rgb_distortion']=torch.zeros(2,3,8);c['rgb_distortion'][...,0]=.25
        uv=torch.tensor([[[[.2,.3],[.8,.9]]]]).repeat(2,3,1,1)
        src=source_uv(uv,c['K'],c['image_hw'],c['rgb_distortion'])
        xy=(uv[0,0].numpy()*8-4)/4;xyz=np.c_[xy,np.ones(2)]
        ref,_=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),c['K'][0,0].numpy(),c['rgb_distortion'][0,0].numpy())
        np.testing.assert_allclose(src[0,0].numpy(),ref.reshape(-1,2)/8,atol=1e-6)
        c['rgb_support']=torch.zeros(2,3,8,8,dtype=torch.bool)
        o=model()(c);self.assertFalse(o['m_frame'].any());self.assertFalse(o['m_vis'].any())

    def test_padding_global_head_invariance(self):
        c=fixture();m=model();a=m(c);cc=copy.deepcopy(c)
        for key in ['semantic','K','RT','head_bbox_norm','gat_vector_world','depth_cm']:
            cc[key][~cc['view_mask']]=float('nan')
        b=m(cc)
        for key in ['inout_probability','global_appearance','view_appearance','camera_geometry']:
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_r5_full_depth_bounded_parity(self):
        from experiments.c0500_ray_v1.candidates import ray_select
        rng=np.random.default_rng(12)
        for count in [0,100,1500]:
            cloud=np.c_[rng.uniform(-100,100,count),rng.uniform(-100,100,count),rng.uniform(30,200,count)].astype(np.float32)
            args=(cloud,np.zeros(3),np.array([0.,0.,1.]),np.array([1.,300.]),100.,'compare',15.)
            a=ray_select(*args,budget=30);b=ray_select_bounded(*args,budget=30)
            np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1]);self.assertEqual(a[2],b[2])
    def test_loss_meter_is_invariant_to_batch_partition(self):
        from .loss import LossMeter
        c=fixture();m=model().eval()
        y=dict(target_xyz_cm=torch.tensor([[20.,0.,100.],[0.,20.,100.]]),target_valid=torch.tensor([True,False]),
            inout=torch.ones_like(c['view_mask'],dtype=torch.float),inout_valid=c['view_mask'])
        _,whole=joint_loss(m(c),y,c);a=LossMeter();a.add(whole);b=LossMeter()
        for j in range(2):
            cc={k:v[j:j+1] for k,v in c.items()};yy={k:v[j:j+1] for k,v in y.items()}
            _,d=joint_loss(m(cc),yy,cc);b.add(d)
        self.assertAlmostEqual(a.result()['total'],b.result()['total'],places=4)
        self.assertEqual(a.result()['counts'],b.result()['counts'])

    def test_compact_head_cache_and_depth_cache_parity(self):
        from .model import pool_heads
        c=fixture();m=model().eval();o=m(c)
        cc=copy.deepcopy(c);cc['head_pooled'],cc['head_pooled_valid']=pool_heads(c)
        cc['cached_depth_known']=o['depth_known'].detach();cc['cached_occluded']=o['occluded'].detach()
        cc.pop('depth_cm');cc.pop('depth_valid')
        oo=m(cc)
        for k in ['initial_direction','probabilities','inout_probability']:
            torch.testing.assert_close(o[k],oo[k],rtol=0,atol=0)
        person={k:v for k,v in cc.items() if k not in ['semantic','query_xyz_cm','query_mask']}
        torch.testing.assert_close(m.predict_initial(c)[1],m.predict_initial(person)[1],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
