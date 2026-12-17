import json,unittest
import numpy as np
from cvgte.geometry import project
from cvgte.relaxed_eyes import relaxed_eye

class RelaxedEyeTests(unittest.TestCase):
    def fixture(self):
        K=np.array([[200.,0,224],[0,200,224],[0,0,1]])
        eyes=np.array([[-.08,-.08,3.],[.08,.08,3.]])
        views=[];detections=[];rtlist=[]
        for i in range(6):
            rt=np.c_[np.eye(3),[(i-2.5)*.6,0,0]];rtlist.append(rt)
            p=project(eyes,K,rt)[0];mid=p.mean(0)
            # Large roll, horizontal nose offset and inverted face order: previously rejected.
            lm=np.vstack([p,mid+[45,-15],mid+[10,-25],mid+[-10,-25]])
            views.append({"head_bbox_xyxy":[mid[0]-40,mid[1]-24,mid[0]+40,mid[1]+36],
                "width":448,"height":448,"K":K.tolist(),"RT":rt.tolist(),"distortion":[0]*5})
            detections.append({"accepted":False,"reason":"nonfrontal_or_large_roll",
                "confidence":.95,"landmarks_full_undistorted":lm.tolist(),"face_box":[0,0,400,400]})
        return {"views":views},{"K":np.tile(K,(6,1,1)),"RT":np.stack(rtlist),
            "eye_details_json":np.array(json.dumps({"detections":detections}))}
    def test_nonfrontal_roll_and_face_ratio_no_longer_rejected(self):
        row,a=self.fixture();eye,info=relaxed_eye(row,a,{})
        np.testing.assert_allclose(eye,[0,0,3],atol=1e-6)
        self.assertEqual(info["method"],"retinaface_two_eye_triangulation")
        self.assertEqual(info["geometry_inlier_count"],6)
    def test_less_than_two_candidates_falls_back_to_head(self):
        row,a=self.fixture();d=json.loads(str(a["eye_details_json"]))
        for v in d["detections"][1:]:v["confidence"]=.5
        a["eye_details_json"]=np.array(json.dumps(d))
        eye,info=relaxed_eye(row,a,{})
        self.assertEqual(info["method"],"head_box_fallback")
        self.assertEqual(info["geometry_inlier_count"],0)
        self.assertEqual(info["fallback_reason"],"fewer_than_two_geometry_candidate_faces")
        np.testing.assert_allclose(eye,[0,0,3],atol=1e-6)
    def test_geometric_outlier_is_not_an_inlier(self):
        row,a=self.fixture();d=json.loads(str(a["eye_details_json"]))
        d["detections"][3]["landmarks_full_undistorted"][0][0]+=40
        a["eye_details_json"]=np.array(json.dumps(d))
        eye,info=relaxed_eye(row,a,{})
        self.assertEqual(info["method"],"retinaface_two_eye_triangulation")
        self.assertFalse(info["detections"][3]["accepted_by_geometry"])
        np.testing.assert_allclose(eye,[0,0,3],atol=1e-6)
    def test_released_gaze_eye_gt_does_not_enter_eye_estimation(self):
        row,a=self.fixture();expected,_=relaxed_eye(row,a,{})
        a["gaze_gt_3d"]=np.array([1e8,2e8,3e8]);a["eye_gt_3d"]=np.array([-999,99,-42])
        actual,_=relaxed_eye(row,a,{})
        np.testing.assert_array_equal(expected,actual)

if __name__=="__main__":unittest.main()
