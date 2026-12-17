"""Find GFIE test frames whose half-normal ray candidates differ from the stored cache and describe the difference."""
import json
from multiprocessing import Pool
import numpy as np
from .common import *
from . import candidates as cand
from .check_rayleigh import one,_S
def chk(sid):
    from . import gfie;from experiments.gfie_c0400_v1 import common as gf
    r=_S["rows"][sid];c=np.load(gfie.CACHE/key(sid));D=gfie.depth_raster(r)
    vv,uu=np.mgrid[3:gf.H0:6,3:gf.W0:6];z=D[vv,uu];m=z>0
    cloud=np.stack([(uu[m]+.5-gf.CX)/gf.FX*z[m],(vv[m]+.5-gf.CY)/gf.FY*z[m],z[m]],-1).astype(np.float32)
    pts,_,meta=cand.ray_select(cloud,c["eye_xyz"].astype(float),c["direction_world"].astype(float),c["distance_interval_m"],float(c["scene_scale_m"]),sid,_S["hn"])
    s=c["points_ray"]
    if np.array_equal(pts,s):return None
    A={tuple(p) for p in pts.tolist()};B={tuple(p) for p in s.tolist()}
    return dict(sample_id=sid,n_new=len(pts),n_stored=len(s),common=len(A&B),same_set=A==B,visible=meta["visible"],pool=meta["pool"])
if __name__=="__main__":
    from . import gfie
    _S["rows"]={r["sample_id"]:r for r in gfie.rows() if r["split"]=="test"};_S["hn"]=load(OUT/"inputs/GFIE/ray_sigma.json")["sigma_deg"]
    with Pool(4) as p:res=[x for x in p.map(chk,list(_S["rows"]),chunksize=16) if x]
    write(OUT/"diag_rayleigh_repro_mismatch.json",dict(n=len(res),frames=res,utc=now()));print(json.dumps(res,indent=1))
