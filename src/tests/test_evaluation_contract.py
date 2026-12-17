"""Independent protocol checks, including tied AP and invalid-location masks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from cvgte.evaluation import average_precision, evaluate_comparison
from cvgte.training import CachedDataset, INPUT_KEYS


class EvaluationContractTests(unittest.TestCase):
    def test_ap_groups_tied_scores_independently_of_order(self):
        self.assertAlmostEqual(average_precision([1,0,1,0],[.8,.8,.2,.2]),.5)
        self.assertAlmostEqual(average_precision([0,1,0,1],[.8,.8,.2,.2]),.5)
        self.assertAlmostEqual(average_precision([1,0,1],[.9,.8,.7]),5/6)
        self.assertEqual(average_precision([1,1],[.2,.2]),1.)
        self.assertIsNone(average_precision([0,0],[.9,.1]))
        self.assertIsNone(average_precision([],[]))

    def test_cached_dataset_passes_only_whitelisted_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            data={'query_xyz_m':np.zeros((2,3),np.float32),'sampled_semantic':np.ones((6,2,1),np.float16),
                  'uv':np.zeros((6,2,2),np.float32),'delta':np.zeros((6,2),np.float32),
                  'valid':np.ones((6,2),bool),'K':np.tile(np.eye(3),(6,1,1)).astype(np.float32),
                  'RT':np.zeros((6,3,4),np.float32),'image_hw':np.ones((6,2),np.float32),
                  'scene_scale_m':np.float32(1.),'target_3d':np.array([999,888,777]),'eye_3d':np.array([111,222,333])}
            label={'sample_id':'train-sample','split':'train','uv':[[.2,.3]]*6,
                   'location_valid':[True]*6,'inout':[1.]*6,'inout_valid':[True]*6}
            for key in ['uv','location_valid','inout','inout_valid']:data['pseudo_'+key]=np.asarray(label[key])
            cache=root/'cache.npz';np.savez(cache,**data)
            labels=root/'labels.jsonl'
            labels.write_text(json.dumps(label)+'\n'+json.dumps(dict(label,sample_id='test-secret',split='test',uv=[[999,999]]*6))+'\n')
            record={'sample_id':'train-sample','split':'train','cache_path':str(cache)}
            pseudo=CachedDataset([record],'pseudo')
            gt=CachedDataset([record],'gt',labels)
            self.assertEqual(set(gt.labels),{'train-sample'})
            a,_,_=pseudo.item(0);b,_,_=gt.item(0)
            self.assertEqual(set(a),set(INPUT_KEYS))
            self.assertNotIn('target_3d',a);self.assertNotIn('eye_3d',a)
            for key in INPUT_KEYS:np.testing.assert_array_equal(a[key],b[key])

    def test_invalid_2d_labels_do_not_enter_distance_and_gt_not_model_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cameras=[f'Cam{i}' for i in range(1,7)]
            row={'sample_id':'Kitchen/mock/0000','split':'test','scene':'Kitchen','cache_path':'unused',
                 'views':[{'camera':c,'head_bbox_xyxy':[0,0,1,1]} for c in cameras]}
            manifest=root/'manifest.jsonl';manifest.write_text(json.dumps(row)+'\n')
            label={'sample_id':row['sample_id'],'split':'test','cameras':cameras,
                   'uv':[[999,999],[.2,.2]]+[[777,777]]*4,'location_valid':[False,True]+[False]*4,
                   'inout':[0,1,0,0,0,0],'inout_valid':[True]*6}
            labels=root/'labels.jsonl';labels.write_text(json.dumps(label)+'\n')
            evaluation=root/'eval.jsonl';evaluation.write_text(json.dumps({'sample_id':row['sample_id'],
                'target_3d':{'valid':True,'xyz_m':[0,0,5]},'eye_3d':{'valid':True,'xyz_m':[0,0,0]}})+'\n')
            model_inputs=[]
            class Dataset:
                def __init__(self,records,source):
                    if source!='none':raise AssertionError('Test inference must not receive supervision')
                def batch(self,indices,device):
                    rt=torch.cat([torch.eye(3),torch.zeros(3,1)],dim=1).repeat(1,6,1,1)
                    return {'query_xyz_m':torch.tensor([[[0.,0.,4.]]]),'RT':rt},None,[row['sample_id']]
            class Model:
                def __init__(self,**kwargs):pass
                def to(self,device):return self
                def eval(self):return self
                def load_state_dict(self,value):pass
                def __call__(self,inputs):
                    if set(inputs)!={'query_xyz_m','RT'}:raise AssertionError('GT leaked to model')
                    model_inputs.append(inputs['query_xyz_m'].clone())
                    return {'gaze_xyz_m':torch.tensor([[0.,0.,4.]]),
                            'reprojected_uv':torch.full((1,6,2),.2),'inout_probability':torch.full((1,6),.5)}
            checkpoint={'model_arguments':{},'state_dict':{},'initial_state_sha256':'same-init',
                        'paired_manifest_sha256':'same-pair','seed':42,'coordinate_unit':'raw_calibration_unit'}
            with patch('cvgte.evaluation.CachedDataset',Dataset),patch('cvgte.evaluation.RayMarchingDecoder',Model),\
                 patch('cvgte.evaluation.torch.load',return_value=checkpoint),\
                 patch('cvgte.evaluation.load_cache',return_value={'eye_xyz_m':np.zeros(3)}),\
                 patch('cvgte.evaluation.render_comparison'):
                metrics=evaluate_comparison(manifest,labels,evaluation,'pseudo.pt','gt.pt',root/'output','cpu')
            self.assertEqual(metrics['test_input_samples'],1)
            self.assertEqual(metrics['pseudo']['distance_2d_normalized']['n'],1)
            self.assertAlmostEqual(metrics['pseudo']['distance_2d_normalized']['mean'],0.,places=6)
            self.assertEqual(metrics['pseudo']['distance_3d']['mean'],1.)
            self.assertEqual(metrics['prediction_failures'],[])
            predictions=[json.loads(x) for x in (root/'output/predictions_pseudo.jsonl').read_text().splitlines()]
            self.assertIsNone(predictions[0]['views'][0]['distance_2d'])
            self.assertIsNone(predictions[0]['views'][0]['gt_uv'])
            self.assertEqual(len(model_inputs),2)
            torch.testing.assert_close(model_inputs[0],model_inputs[1])

if __name__=='__main__':unittest.main()
