"""Seven portfolio-selection criteria, evaluated on the same inputs."""
import numpy as np
from scipy.spatial.distance import cdist
from trade import evaluate,best,tail,tv_value
def select(arm,g,z,b,D,ix,x):
    F=evaluate(ix,g,z,D,b)
    if arm=='b2_minimax_regret':return best(-np.max(F.max(0)-F,axis=1))
    if arm=='b5_support_maximin':return best(F.min(1))
    if arm=='b1_partitioned_cvar':
        sev=(1-z).sum(1);splits=np.unique(np.quantile(sev,[.25,.5,.75],method='inverted_cdf'))
        group=np.searchsorted(splits,sev,side='left');loss=np.maximum(0.,D-F)
        risk=sum(j.mean()*tail(loss[:,j]) for k in np.unique(group) for j in [group==k])
        return best(F.mean(1)-.15*risk)
    bits,first,ct=np.unique(z,axis=0,return_index=True,return_counts=True)
    mass=ct/len(z);F0=F[:,first]
    if arm=='b7_conditional_tv':
        col=min(range(len(g)),key=lambda j:(-x['wx'][j],x['acts'][j]))
        event=bits[:,col].astype(bool)
        return best([sum(float(mass[e].sum())*tv_value(f[e],mass[e]/mass[e].sum(),.10) for e in (event,~event) if e.any()) for f in F0])
    dist=cdist(bits,bits,metric='hamming')
    if arm=='b11_winf_one_flip':
        near=dist<=1/z.shape[1]+1e-12
        return best(sum(mass[i]*F0[:,mask].min(1) for i,mask in enumerate(near)))
    aspiration=.95*F.mean(1).max() if arm=='b12_robust_satisficing' else None
    out=[]
    for f in F0:
        levels,ident=np.unique(f,return_inverse=True)
        if len(levels)==1:
            out.append(float(levels[0]) if arm=='b3_wasserstein' else (0. if levels[0]>=aspiration else -np.inf));continue
        if arm=='b12_robust_satisficing' and mass@f<aspiration-1e-12:out.append(-np.inf);continue
        if arm=='b12_robust_satisficing' and levels[0]>=aspiration:out.append(-0.);continue
        d=np.stack([dist[:,ident==j].min(1) for j in range(len(levels))],axis=1)
        pos=d[d>0];assert len(pos)
        lo,hi=0.,float(np.ptp(levels)/pos.min())
        if arm=='b12_robust_satisficing':
            for _ in range(55):
                u=(lo+hi)/2
                if mass@np.min(levels+u*d,axis=1)>=aspiration-1e-12:hi=u
                else:lo=u
            out.append(-hi)
        elif arm=='b3_wasserstein':
            inds=np.arange(len(d))
            for _ in range(70):
                u=(lo+hi)/2;q=levels+u*d;j=q.argmin(1)
                value=float(mass@q[inds,j]-u*.05);der=float(mass@d[inds,j]-.05)
                if abs(der)*(hi-lo)<=1e-12 or hi-lo<=1e-12:break
                if der>0:lo=u
                else:hi=u
            out.append(value)
        else:raise KeyError(arm)
    return best(out)
