"""W3 label-free continuous-volume / cached Pi3X surface candidates.
No model, label reader or training dependency. Float coordinates are raw calibration units.
"""
import numpy as np
from scipy.stats import qmc
from .sampling import paired_seed

BUDGET = 1200
RATIOS = {"space1200_surface0": (1200,0), "space900_surface300": (900,300),
          "space600_surface600": (600,600), "space300_surface900": (300,900),
          "space0_surface1200": (0,1200)}
VOXEL_FRACTION = .003

def basis(direction):
    g=np.asarray(direction,dtype=float)
    n=np.linalg.norm(g)
    if g.shape!=(3,) or not np.isfinite(g).all() or n<1e-8:
        raise ValueError("invalid input direction")
    g=g/n
    ref=np.array([0.,1.,0.]) if abs(g[1])<=.99 else np.array([1.,0.,0.])
    right=np.cross(g,ref);right/=np.linalg.norm(right)
    return right,np.cross(right,g),g

def inside(points,eye,direction,theta,interval):
    v=np.asarray(points,float)-np.asarray(eye,float)
    right,up,g=basis(direction);z=v@g;rho=np.linalg.norm(v,axis=1)
    lo,hi=map(float,interval)
    return (np.isfinite(v).all(1)&(z>0)&(rho>=lo)&(rho<=hi)&
            (np.maximum(abs(v@right),abs(v@up))<=z*np.tan(np.deg2rad(theta))))

def volume_points(eye,direction,theta,interval,count,seed):
    """Uniform Euclidean volume in the square angular cone's spherical shell.
    Scrambled Sobol slope proposals + cos^3 rejection => uniform solid angle.
    Cubic radial CDF => uniform volume, NOT uniform radial distance.
    """
    eye=np.asarray(eye,float);lo,hi=map(float,interval)
    if eye.shape!=(3,) or not np.isfinite(eye).all() or not (0<=lo<hi) or not (0<theta<60):
        raise ValueError("invalid cone bounds")
    right,up,g=basis(direction)
    sobol=qmc.Sobol(4,scramble=True,seed=int(seed)%(2**32))
    u=sobol.random_base2(14)
    t=np.tan(np.deg2rad(theta));xy=(u[:,:2]*2-1)*t
    jac=(1+(xy*xy).sum(1))**(-1.5)
    take=u[:,3]<jac
    u,xy=u[take][:count],xy[take][:count]
    if len(u)!=count:raise ValueError("insufficient Sobol proposals")
    dirs=g+xy[:,0,None]*right+xy[:,1,None]*up
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    rho=(lo**3+u[:,2]*(hi**3-lo**3))**(1/3)
    return (eye+dirs*rho[:,None]).astype(np.float32)

def surface_pool(cloud,eye,direction,theta,interval,scale):
    """One original cloud point per eye-anchored voxel; no invented surface."""
    cloud=np.asarray(cloud,float)
    p=cloud[inside(cloud,eye,direction,theta,interval)]
    before=len(p)
    if before==0:return np.empty((0,3),np.float32),dict(raw_surface_points=0,voxel_surface_points=0)
    size=float(scale)*VOXEL_FRACTION
    if not np.isfinite(size) or size<=0:raise ValueError("invalid scene scale")
    keys=np.floor((p-eye)/size).astype(np.int64)
    center=np.asarray(eye)+(keys+.5)*size
    dist=((p-center)**2).sum(1)
    # Pick nearest original point to voxel centre; ties use original XYZ.
    order=np.lexsort((p[:,2],p[:,1],p[:,0],dist,keys[:,2],keys[:,1],keys[:,0]))
    k=keys[order];first=np.r_[True,np.any(k[1:]!=k[:-1],axis=1)]
    out=p[order[first]].astype(np.float32)
    return out,dict(raw_surface_points=before,voxel_surface_points=len(out))

def candidates(pool,sid,variant,epoch=0,jitter=False,seed=42):
    ns,nf=RATIOS[variant]
    token=paired_seed(sid,int(epoch) if jitter else 0,seed)
    space=volume_points(pool["eye"],pool["direction"],float(pool["theta"]),
                        pool["interval"],BUDGET,token)
    surface=np.asarray(pool["surface"],np.float32)
    rng=np.random.default_rng(token)
    count=min(nf,len(surface))
    order=rng.permutation(len(surface))[:count]
    fallback=nf-count
    # No duplicated cloud points to fake 1200 independent candidates.
    points=np.concatenate([space[:ns+fallback],surface[order]],axis=0)
    if points.shape!=(BUDGET,3) or not np.isfinite(points).all():
        raise ValueError("invalid candidate budget")
    return points,dict(requested_space=ns,requested_surface=nf,actual_space=ns+fallback,
                       actual_surface=count,surface_shortfall=fallback,
                       surface_pool_points=len(surface),
                       fallback_reason="insufficient_unique_surface_voxels" if fallback else None)
