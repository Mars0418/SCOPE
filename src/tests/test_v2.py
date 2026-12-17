import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from cvgte.geometry import cone_rays,project
from cvgte.sampling import radial_interval,generate_queries,align_camera_centers
from cvgte.eyes import estimate_eye,frontal_quality
from cvgte.training import CachedDataset
from cvgte.model import RayMarchingDecoder,self_supervised_loss

class V2Tests(unittest.TestCase):
    def test_p95_is_eye_distance_not_camera_z_and_no_frustum(self):
        eye=np.array([100.,0,0])
        cloud=np.array([[100.,0,float(i)] for i in range(1,101)])
        interval=radial_interval(eye,cloud,np.ones(100,bool),.1,95)
        np.testing.assert_allclose(interval,[.1,95.05],atol=1e-5)
        values={'eye_xyz_m':eye,'rays_world':cone_rays([1,0,0]),
            'distance_interval_m':interval,'points_per_ray':48}
        self.assertEqual(generate_queries(values,'sid').shape,(1200,3))

    def test_jitter_paired_reproducible_and_changes_each_epoch(self):
        a={'eye_xyz_m':np.array([0.,0,2]),'rays_world':cone_rays([0,0,1]),
            'distance_interval_m':np.array([.1,5]),'points_per_ray':48}
        p=generate_queries(a,'id',1,42,True)
        np.testing.assert_array_equal(p,generate_queries(a,'id',1,42,True))
        self.assertFalse(np.array_equal(p,generate_queries(a,'id',2,42,True)))
        fixed=generate_queries(a,'id',0,42,False)
        self.assertFalse(np.array_equal(p,fixed))
        self.assertLessEqual(np.linalg.norm(p-a['eye_xyz_m'],axis=-1).max(),5.00001)
        # Perturbations lie on original rays, not angular perturbations.
        ray=np.repeat(a['rays_world'],48,axis=0)
        self.assertLess(np.linalg.norm(np.cross(p-a['eye_xyz_m'],ray),axis=-1).max(),1e-5)

    def test_calibration_alignment_without_gt(self):
        src=np.tile(np.eye(4),(6,1,1))
        src[:,:3,3]=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,1,1]])
        dst=src.copy();dst[:,:3,3]=src[:,:3,3]*100+[20,-10,3]
        scale,rot,trans,residual,angles=align_camera_centers(src,dst)
        self.assertAlmostEqual(scale,100)
        np.testing.assert_allclose(trans,[20,-10,3])
        self.assertLess(residual,1e-6)
        self.assertLess(np.max(angles),1e-5)

    def test_eye_detection_triangulates_and_timestamp_fallback(self):
        K=np.array([[100.,0,64],[0,100,64],[0,0,1]])
        eyes=np.array([[-.05,0,3],[.05,0,3]])
        cameras=[];detection=[];fallback=[]
        for i in range(3):
            rt=np.c_[np.eye(3),np.array([(i-1)*.6,0,0])]
            cameras.append({'K':K,'RT':rt})
            pixels=project(eyes,K,rt)[0]
            detection.append({'accepted':True,'eyes':pixels.tolist()})
            fallback.append(project([0,0,3],K,rt)[0])
        eye,err,info=estimate_eye(detection,cameras,fallback,[0,1,2],{})
        np.testing.assert_allclose(eye,[0,0,3],atol=1e-6)
        self.assertEqual(info['method'],'retinaface_two_eye_triangulation')
        detection[1]['accepted']=detection[2]['accepted']=False
        eye,err,info=estimate_eye(detection,cameras,fallback,[0,1,2],{})
        self.assertEqual(info['method'],'head_box_fallback')
        self.assertEqual(info['fallback_reason'],'fewer_than_two_reliable_frontal_faces')

    def test_frontal_gate_without_annotation(self):
        p=np.array([[30,30],[70,30],[50,55],[35,75],[65,75]])
        self.assertTrue(frontal_quality(p,[0,0,100,100],{})[0])
        p[2,0]=80
        self.assertFalse(frontal_quality(p,[0,0,100,100],{})[0])

    def test_dynamic_dataset_groups_and_loss(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'cache.npz'
            K=np.tile(np.array([[16.,0,8],[0,16,8],[0,0,1]]),(6,1,1)).astype(np.float32)
            RT=np.tile(np.c_[np.eye(3),np.zeros(3)],(6,1,1)).astype(np.float32)
            arrays={'cache_version':np.int32(2),'semantic':np.ones((6,16,8,8),np.float16),
                'depth_m':np.full((6,16,16),3.,np.float32),'depth_valid':np.ones((6,16,16),bool),
                'K':K,'RT':RT,'image_hw':np.full((6,2),16,np.float32),'scene_scale_m':np.float32(3),
                'eye_xyz_m':np.array([0,0,2],np.float32),'rays_world':cone_rays([0,0,1],3).astype(np.float32),
                'distance_interval_m':np.array([.1,2],np.float32),'points_per_ray':np.int32(8)}
            labels={'uv':[[.5,.5]]*6,'location_valid':[True]*6,'inout':[1.]*6,'inout_valid':[True]*6}
            arrays.update({'pseudo_'+k:np.asarray(v) for k,v in labels.items()})
            np.savez(f,**arrays)
            record={'sample_id':'x','split':'train','cache_path':str(f)}
            label_file=Path(t)/'labels.jsonl';label_file.write_text(json.dumps(dict(record,**labels))+'\n')
            a=CachedDataset([record],'pseudo',str(label_file));b=CachedDataset([record],'gt',str(label_file))
            a.set_epoch(2,True);b.set_epoch(2,True)
            x,y,_=a.batch([0],'cpu');x2,y2,_=b.batch([0],'cpu')
            for k in x: torch.testing.assert_close(x[k],x2[k],rtol=0,atol=0)
            self.assertNotIn('sampled_semantic',x)
            model=RayMarchingDecoder(semantic_dim=16,depth_dim=8,hidden=16)
            pred=model(x);loss,detail=self_supervised_loss(pred,y);loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

if __name__=='__main__': unittest.main()
