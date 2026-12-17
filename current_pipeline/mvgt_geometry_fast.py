"""Boolean cross-view support and lexicographically ordered first-point voxel merge."""
import numpy as np
from geometry_optimized import _pool

def supported(points, valid, intrinsics, poses, tol=.03):
    transforms = np.linalg.inv(poses)[:, :3]
    n, h, w = valid.shape
    keep = np.zeros_like(valid)
    def one(i):
        indices = np.flatnonzero(valid[i])
        world = points[i].reshape(-1, 3)[indices]
        pending = np.arange(len(indices))
        for j in range(n):
            if j == i or not pending.size:
                continue
            query = world[pending]
            transform = transforms[j]
            cam = query @ transform[:, :3].T + transform[:, 3]
            pixel = cam @ intrinsics[j].T
            z = cam[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                uv = pixel[:, :2] / pixel[:, 2:]
            q = np.flatnonzero(np.isfinite(uv).all(1) & (z > 0) &
                (uv[:,0]>=0) & (uv[:,0]<w) & (uv[:,1]>=0) & (uv[:,1]<h))
            if not q.size:
                continue
            xy = np.rint(uv[q]).astype(int)
            x = xy[:,0].clip(0,w-1)
            y = xy[:,1].clip(0,h-1)
            good = valid[j,y,x]
            q = q[good]
            if not q.size:
                continue
            other = points[j,y[good],x[good]]
            other_cam = other @ transform[:, :3].T + transform[:, 3]
            scale = np.maximum(z[q],1e-8)
            agree = (np.abs(other_cam[:,2]-z[q])/scale <= tol) & (np.linalg.norm(other-query[q],axis=-1)<=tol*scale)
            matched = q[agree]
            keep[i].reshape(-1)[indices[pending[matched]]] = True
            remaining = np.ones(len(pending),bool)
            remaining[matched] = False
            pending = pending[remaining]
    list(_pool.map(one,range(n)))
    return keep

def voxel_points(points, size):
    if not len(points):
        return points
    keys = np.floor(points/size).astype(np.int64)
    low, high = keys.min(0), keys.max(0)
    spans = [int(hi)-int(lo)+1 for lo,hi in zip(low,high)]
    if spans[0]*spans[1]*spans[2] >= 2**63:
        _, first = np.unique(keys,axis=0,return_index=True)
    else:
        shifted = keys-low
        packed = (shifted[:,0]*spans[1]+shifted[:,1])*spans[2]+shifted[:,2]
        _, first = np.unique(packed,return_index=True)
    return points[first]
