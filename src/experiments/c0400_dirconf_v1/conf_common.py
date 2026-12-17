"""Direction confidence: heteroscedastic vMF around the FIXED input direction (the one C0400 receives).
log kappa = f(features); features are inference-time only; fitted on training samples only.
Training samples receive cross-fitted kappa (5-fold within train) so the model input is not in-sample optimistic."""
import math,numpy as np,torch
from scipy.stats import spearmanr,pearsonr

def logC3(k):return torch.log(k)-math.log(2*math.pi)-torch.log1p(-torch.exp(-2*k))-k

class KappaModel(torch.nn.Module):
    def __init__(s,nf,kind):
        super().__init__();s.lin=torch.nn.Linear(nf,1);torch.nn.init.zeros_(s.lin.weight)
        with torch.no_grad():s.lin.bias.fill_(math.log(30.))
        s.mlp=None
        if kind=='mlp':
            s.mlp=torch.nn.Sequential(torch.nn.Linear(nf,16),torch.nn.Tanh(),torch.nn.Linear(16,1));torch.nn.init.zeros_(s.mlp[2].weight);torch.nn.init.zeros_(s.mlp[2].bias)
    def forward(s,F):
        z=s.lin(F)[:,0]
        if s.mlp is not None:z=z+s.mlp(F)[:,0]
        return z.clamp(-3,9)          # log kappa

def nll(logk,cos):
    k=logk.exp();return -(logC3(k)+k*cos)

def fit(F,err_deg,kind='lin',steps=600,wd=1e-3,seed=0):
    torch.manual_seed(seed);F=torch.tensor(F,dtype=torch.float32);c=torch.tensor(np.cos(np.radians(err_deg)),dtype=torch.float32)
    m=KappaModel(F.shape[1],kind);opt=torch.optim.Adam(m.parameters(),lr=.03)
    for _ in range(steps):
        opt.zero_grad();l=nll(m(F),c).mean()+wd*sum((p**2).sum() for n,p in m.named_parameters() if 'bias' not in n);l.backward();opt.step()
    return m

def predict(m,F):
    with torch.no_grad():return m(torch.tensor(F,dtype=torch.float32)).numpy().astype(float)

def standardizer(F):
    mu=F.mean(0);sd=F.std(0)+1e-6;return mu,sd

def crossfit(F,err,kind,k=5,seed=0):
    idx=np.random.default_rng(seed).permutation(len(F));out=np.zeros(len(F))
    for j in range(k):
        te=idx[j::k];tr=np.setdiff1d(idx,te);m=fit(F[tr],err[tr],kind);out[te]=predict(m,F[te])
    return out

def vmf_cdf(kap,ang):c=1-np.cos(np.radians(ang));return (1-np.exp(-kap*c))/(1-np.exp(-2*kap))

def report(logk,err):
    """offline quality: correlation of confidence with actual initial error and vMF coverage"""
    kap=np.exp(logk);cdf=vmf_cdf(kap,err)
    # predicted angular scale: median angle of vMF ~ acos(1+log(.5)/kappa) (large kappa approx)
    sig=np.degrees(np.arccos(np.clip(1+np.log(.5+.5*np.exp(-2*kap))/kap,-1,1)))
    nl=float(nll(torch.tensor(logk,dtype=torch.float32),torch.tensor(np.cos(np.radians(err)),dtype=torch.float32)).mean())
    q=np.quantile(logk,[1/3,2/3]);grp=np.digitize(logk,q)
    return dict(n=int(len(err)),nll=nl,spearman_logk_err=float(spearmanr(logk,err).correlation),pearson_logk_err=float(pearsonr(logk,err)[0]),
        spearman_pred_median_vs_err=float(spearmanr(sig,err).correlation),cov50=float((cdf<=.5).mean()),cov68=float((cdf<=.68).mean()),cov95=float((cdf<=.95).mean()),
        err_by_conf_tercile={['low','mid','high'][g]:float(err[grp==g].mean()) for g in range(3)},
        pred_median_deg_mean=float(sig.mean()),err_mean=float(err.mean()))
