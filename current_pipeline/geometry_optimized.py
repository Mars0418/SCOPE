from fast_geometry import zmin
import numpy as np
from concurrent.futures import ThreadPoolExecutor
_pool=ThreadPoolExecutor(max_workers=4)
def correspondence_filter(points,valid,K,poses,relative_tolerance=.03):
    """Accept support from >=1 other view; no surface averaging or hidden inpainting."""
    points=np.asarray(points);valid=np.asarray(valid)&np.isfinite(points).all(-1)
    n,h,w=valid.shape;RT=np.linalg.inv(poses)[:,:3]
    support=np.zeros(valid.shape,np.uint8);tested=np.zeros(valid.shape,np.uint8)

    def process_view(i):
        idx=np.flatnonzero(valid[i]);p=points[i].reshape(-1,3)[idx]
        total=np.zeros(len(p),np.uint8);available=np.zeros(len(p),np.uint8)
        for j in range(n):
            if i==j:continue
            cam=p@RT[j,:,:3].T+RT[j,:,3];pix=cam@K[j].T
            z=cam[:,2]
            with np.errstate(divide='ignore',invalid='ignore'):
                uv=pix[:,:2]/pix[:,2:]
            safe=np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
            q=np.flatnonzero(safe)
            if not len(q):continue
            xy=np.rint(uv[q]).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1)
            good=valid[j,xy[:,1],xy[:,0]];q=q[good];xy=xy[good]
            if not len(q):continue
            other=points[j,xy[:,1],xy[:,0]]
            othercam=other@RT[j,:,:3].T+RT[j,:,3]
            relative=np.abs(othercam[:,2]-z[q])/np.maximum(z[q],1e-8)
            # Behind the visible target surface = occluded; excluded from consistency denominator.
            visible=z[q]<=othercam[:,2]*(1+relative_tolerance)
            available[q[visible]]+=1
            dist=np.linalg.norm(other-p[q],axis=-1)
            agree=(relative<=relative_tolerance)&(dist<=relative_tolerance*np.maximum(z[q],1e-8))
            total[q[agree]]+=1


        support[i].reshape(-1)[idx]=total;tested[i].reshape(-1)[idx]=available
    list(_pool.map(process_view,range(n)))
    refined=valid&(support>=1)
    return refined,support,{'diagnostics_omitted':True}

def rasterize_depth(points,valid,K,poses,height,width):
    """Official camera-Z z-buffer; no depth hallucination or gaze input."""
    cloud=np.asarray(points)[np.asarray(valid)&np.isfinite(points).all(-1)]
    def process_view(i):
        rt=np.linalg.inv(poses[i]);camera=cloud@rt[:3,:3].T+rt[:3,3]
        z=camera[:,2];pixel=camera@K[i].T
        with np.errstate(divide='ignore',invalid='ignore'):uv=pixel[:,:2]/pixel[:,2:]
        m=(z>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        xy=np.floor(uv[m]+.5).astype(int);xy[:,0]=np.clip(xy[:,0],0,width-1);xy[:,1]=np.clip(xy[:,1],0,height-1)
        depth=zmin(xy[:,1]*width+xy[:,0],z[m],height*width)
        return np.where(np.isfinite(depth),depth,0).reshape(height,width)
    depth=np.stack(list(_pool.map(process_view,range(len(poses)))))
    return depth,depth>0
