
"""CPU geometry invariants, requiring neither model weights nor gaze GT."""
import sys,unittest,tempfile
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'src'))
from cvgte.reconstruction import align_native,correspondence_filter,voxel_merge,write_ply
from cvgte.sampling import unproject_depth
class GeometryChecks(unittest.TestCase):
    def test_joint_planar_support(self):
        K=np.tile(np.array([[10.,0,4],[0,10,4],[0,0,1]]),(2,1,1))
        poses=np.tile(np.eye(4),(2,1,1));poses[1,0,3]=1.
        points=np.stack([unproject_depth(np.full((8,8),10.),K[i],np.linalg.inv(poses)[i,:3]) for i in range(2)])
        mask=np.ones((2,8,8),bool)
        filtered,support,stats=correspondence_filter(points,mask,K,poses)
        self.assertEqual(int(filtered.sum()),112)
        self.assertEqual(stats['consistent_points'],112)
        self.assertLess(stats['crossview_relative_depth_error']['median'],1e-10)
    def test_invalid_source_is_excluded(self):
        K=np.tile(np.eye(3),(2,1,1));poses=np.tile(np.eye(4),(2,1,1))
        pts=np.ones((2,2,2,3));pts[0,0,0]=np.nan
        f,_,_=correspondence_filter(pts,np.ones((2,2,2),bool),K,poses)
        self.assertFalse(f[0,0,0])
    def test_global_similarity(self):
        p=np.tile(np.eye(4),(6,1,1));p[:,:3,3]=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,0],[0,1,1]])
        R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        target=p.copy();target[:,:3,3]=3*(p[:,:3,3]@R.T)+[8,9,10];target[:,:3,:3]=R
        point=np.array([[[[.1,.2,.3]]]])
        aligned,d=align_native(point,p,target)
        np.testing.assert_allclose(aligned,3*(point@R.T)+[8,9,10],atol=1e-5)
        self.assertLess(d['camera_center_relative_rms'],1e-10)
        self.assertAlmostEqual(d['scale'],3.)
    def test_voxel_and_ply(self):
        points=np.array([[.1,.1,.1],[.2,.2,.2],[2.,0,0]],np.float32);rgb=np.zeros((3,3),np.uint8)
        p,c=voxel_merge(points,rgb,1.)
        self.assertEqual(len(p),2)
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs/geometry_compare_4scenes') as t:
            path=Path(t)/'test.ply';write_ply(path,p,c)
            b=path.read_bytes();header,body=b.split(b'end_header\n',1)
            self.assertIn(b'element vertex 2',header);self.assertEqual(len(body),30)
if __name__=='__main__':unittest.main()
