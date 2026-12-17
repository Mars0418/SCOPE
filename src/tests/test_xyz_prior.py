import copy
import unittest
import torch
from cvgte.model_xyz import MultiViewXYZDecoder,direct_xyz_loss
from cvgte.model_xyz_prior import MultiViewXYZPriorDecoder,PRIOR_INPUT_KEYS
from test_xyz import toy_inputs


class PriorTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(2);torch.manual_seed(42)
    def inputs(self):
        value=toy_inputs();b,v=value['semantic'].shape[:2]
        value.update(prior_heatmap=torch.rand(b,v,64,64),prior_inout_probability=torch.rand(b,v),prior_valid=torch.ones(b,v,dtype=torch.bool))
        return value
    def model(self): return MultiViewXYZPriorDecoder(semantic_dim=8,dimension=32,heads=4,local_layers=2,decoder_layers=3,dropout=0.)
    def test_zero_initialization_matches_baseline(self):
        inputs=self.inputs();model=self.model().eval();baseline=MultiViewXYZDecoder(**model.arguments).eval()
        baseline.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('prior_encoder.')})
        with torch.no_grad(): a,b=model(inputs),baseline(inputs)
        torch.testing.assert_close(a['gaze_xyz'],b['gaze_xyz'],atol=0,rtol=0)
        torch.testing.assert_close(a['inout_logits'],b['inout_logits'],atol=0,rtol=0)
    def test_trainable_prior_frozen_image_inputs(self):
        inputs=self.inputs();inputs['semantic'].requires_grad_(True);inputs['prior_heatmap'].requires_grad_(True)
        model=self.model();out=model(inputs)
        labels=dict(uv=torch.full((2,3,2),.5),location_valid=torch.ones(2,3,dtype=torch.bool),inout=torch.ones(2,3),inout_valid=torch.ones(2,3,dtype=torch.bool))
        loss,_=direct_xyz_loss(out,labels);loss.backward()
        self.assertIsNone(inputs['semantic'].grad);self.assertIsNone(inputs['prior_heatmap'].grad)
        self.assertGreater(float(model.prior_encoder[-1].weight.grad.abs().sum()),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
    def test_missing_prior_cannot_become_fake_heatmap(self):
        inputs=self.inputs();inputs['prior_valid'][:,1]=False;model=self.model().eval()
        torch.nn.init.normal_(model.prior_encoder[-1].weight,std=.1)
        changed=copy.deepcopy(inputs);changed['prior_heatmap'][:,1]=123;changed['prior_inout_probability'][:,1]=123
        with torch.no_grad(): a,b=model(inputs),model(changed)
        torch.testing.assert_close(a['gaze_xyz'],b['gaze_xyz'])
    def test_view_permutation(self):
        inputs=self.inputs();model=self.model().eval();torch.nn.init.normal_(model.prior_encoder[-1].weight,std=.1)
        p=torch.tensor([2,0,1]);changed={k:(v[:,p] if k not in ('world_origin','world_scale') else v) for k,v in inputs.items()}
        with torch.no_grad(): a,b=model(inputs),model(changed)
        torch.testing.assert_close(a['gaze_xyz'],b['gaze_xyz'],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(a['inout_logits'][:,p],b['inout_logits'],atol=2e-5,rtol=2e-5)
    def test_no_supervision_in_allowed_inputs(self):
        self.assertFalse(any(term in key for key in PRIOR_INPUT_KEYS for term in ('gt','eye','depth','label','visibility')))

if __name__=='__main__': unittest.main()
