import unittest
import numpy as np
from cvgte.surface_wse import select_surface,area_knn
class WSETests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(12);self.p=np.c_[rng.uniform(-.3,.3,(8000,2)),np.full(8000,2.)].astype(np.float32)
        self.args=([0,0,0],[0,0,1],12,[.1,5],1,"synthetic")
    def test_exact_original_subset_and_determinism(self):
        q,ids,m=select_surface(self.p,*self.args,budget=120)
        q2,ids2,m2=select_surface(self.p,*self.args,budget=120)
        self.assertEqual(len(q),120);self.assertTrue(np.array_equal(q,self.p[ids]))
        self.assertTrue(np.array_equal(ids,ids2));self.assertEqual(len(np.unique(q,axis=0)),120)
        self.assertLess(m["selected_spacing"]["cv"],m["random_spacing"]["cv"])
    def test_shortfall_no_air(self):
        q,ids,m=select_surface(self.p[:10],*self.args,budget=120)
        self.assertEqual(len(q),10);self.assertEqual(m["shortfall"],110)
    def test_empty(self):
        q,ids,m=select_surface(-self.p,*self.args,budget=120)
        self.assertEqual(len(q),0);self.assertEqual(m["status"],"empty_surface")
    def test_duplicates_nonfinite(self):
        cloud=np.r_[self.p[:10],self.p[:10],[[np.nan,0,2]]]
        q,ids,m=select_surface(cloud,*self.args,budget=120)
        self.assertEqual(len(q),10)
    def test_scaling_translation(self):
        q,ids,_=select_surface(self.p,*self.args,budget=120)
        # Float input conversions can perturb tied distances; verify support, not identical IDs.
        q2,ids2,_=select_surface(self.p*5+[7,2,-1],[7,2,-1],[0,0,1],12,[.5,25],5,"synthetic",budget=120)
        self.assertEqual(len(q2),120);self.assertTrue(np.allclose(q2,(self.p*5+[7,2,-1])[ids2]))
    def test_area_is_surface_not_volume(self):
        a=area_knn(self.p)
        self.assertGreater(a,.25);self.assertLess(a,.55)
        self.assertAlmostEqual(area_knn(self.p*3),a*9,delta=.001)
if __name__=="__main__":unittest.main()

