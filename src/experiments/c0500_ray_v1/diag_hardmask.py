"""How much the R6/R7 hard per-view visibility mask removes, with the exact model rule (model.py): a (point, view) pair with a
valid RGB projection is masked when the sensed depth there is trustworthy and (z_point - depth)/scale > .03. No model weights
needed (input-only). python -m experiments.c0500_ray_v1.diag_hardmask DATASET FOLD SPLIT [LIMIT]"""
import sys,json
import numpy as np,torch
from torch.nn import functional as F
from cvgte.model import camera_project
from cvgte.model_xyz_geometry import sample_maps
from .common import *
from .data import Dataset
def main(ds,fold,split,lim=None):
    d=Dataset(ds,fold,VARIANTS['R6'],split,labels=False);idx=d.usable_indices()[:lim]
    tot=dict(samples=0,pairs_valid=0,pairs_trusted=0,pairs_masked=0,points=0,points_masked_any=0,points_masked_all=0,points_unsupported_after=0,views_per_point=[])
    for s in range(0,len(idx),8):
        x,_,_=d.batch(idx[s:s+8],'cpu');pts=x['query_xyz_m'].float();mask=x['query_mask'].bool()
        uv,z,valid=camera_project(pts,x['K'],x['RT'],x['image_hw']);uv=torch.nan_to_num(uv,nan=-10.,posinf=10.,neginf=-10.);valid=valid&mask[:,None]
        surf=sample_maps(x['depth_m'].float()[:,:,None],uv).squeeze(-1);b,v,h,w=x['depth_valid'].shape
        q=F.grid_sample(x['depth_valid'].float().reshape(b*v,1,h,w),(2*uv-1).reshape(b*v,1,-1,2),mode='nearest',align_corners=False).reshape(b,v,-1)
        tr=valid&(q>.5)&torch.isfinite(surf)&(surf>0);S=x['scene_scale_m'].float()[:,None,None]
        hid=tr&((z-surf)/S>.03);vis=valid&~hid
        tot['samples']+=b;tot['pairs_valid']+=int(valid.sum());tot['pairs_trusted']+=int(tr.sum());tot['pairs_masked']+=int(hid.sum())
        pv=valid.any(1)&mask;tot['points']+=int(pv.sum());tot['points_masked_any']+=int((hid.any(1)&pv).sum())
        tot['points_masked_all']+=int((pv&~vis.any(1)).sum());tot['views_per_point']+=valid.sum(1)[pv].tolist()
    vp=tot.pop('views_per_point')
    r=dict(dataset=ds,fold=fold,split=split,pool='ray',**tot,mean_valid_views_per_point=float(np.mean(vp)),
        frac_pairs_masked=tot['pairs_masked']/max(tot['pairs_valid'],1),frac_points_masked_in_some_view=tot['points_masked_any']/max(tot['points'],1),
        frac_points_without_any_visible_view=tot['points_masked_all']/max(tot['points'],1),utc=now())
    write(OUT/'diag_hardmask'/f'{ds}_{fold}_{split}.json',r);print(json.dumps(r,indent=1))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else None)
