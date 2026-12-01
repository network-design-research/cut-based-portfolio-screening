"""Exact screening and scenario scoring for three-partner trade portfolios."""
from math import ceil
import numpy as np
def budget(g,z,b,D,ix,mode='full'):
    # Exact dyadic encoding of the supplied real-valued coefficients. NOT integer rounding.
    fs=[float(x).as_integer_ratio() for x in [b,D,*g]];sc=max(d for n,d in fs)
    b,D,*G=[n*(sc//d) for n,d in fs];assert min(G)>=0 and 0<=b and 0<D
    n,m=z.shape;k=(n+4)//5;norm=20*k*n*sc
    # Scores are integers on this internal scale; keep every contender within the archive tie threshold.
    eps=(norm+10**10-1)//10**10
    cnt=z.sum(0).astype(int); order=sorted(range(m),key=lambda i:(-G[i]*int(cnt[i]),i))
    warm=tuple(sorted(order[:3])); masks=np.arange(8);bits=((masks[:,None]>>np.arange(3))&1)
    def work(p,details=False):
        i,j,h=p;code=z[:,i]+2*z[:,j]+4*z[:,h]; freq=np.bincount(code,minlength=8)
        raw=[b+sum(G[u] for u,on in zip(p,bb) if on) for bb in bits]
        f=[min(D,x) for x in raw]; order8=sorted(range(8),key=f.__getitem__)
        need=k;pen=0
        for e in order8:
            used=min(need,int(freq[e]));pen+=used*(D-f[e]);need-=used
            if not need:break
        val=20*k*sum(int(vv)*vv2 for vv,vv2 in zip(freq,f))-3*n*pen
        if not details:return val
        # Any fixed k-scenario tail yields a global upper support; use a worst tail at warm.
        rank=np.argsort(np.array([order8.index(i) for i in range(8)])[code],kind='stable')[:k]
        weights=np.full(n,20*k,np.int64)
        if mode!='no_tail':weights[rank]+=3*n
        linear=np.ones(n,bool) if mode=='no_cap' else np.array([r<=D for r in raw])[code]
        wl=weights*linear
        const=int(wl.sum())*b+int((weights-wl).sum())*D-(0 if mode=='no_tail' else 3*n*k*D)
        co=[int(q)*u for q,u in zip(wl@z,G)]
        assert mode in ('full','no_tail','no_cap','no_filter') and const+sum(co[j] for j in p)>=val
        if mode=='full':assert const+sum(co[j] for j in p)==val
        return val,const,co
    L,t,c=work(warm,True); certified_best=L; vals={warm:L}
    for arr in ix:
        p=tuple(map(int,arr))
        if p in vals or (mode!='no_filter' and t+sum(c[j] for j in p)<certified_best-eps):continue
        val=work(p);assert val<=t+sum(c[j] for j in p)
        vals[p]=val;certified_best=max(certified_best,val)
    p=min(p for p,x in vals.items() if (certified_best-x)*10**10<=norm)
    return p,certified_best/norm,len(vals),vals[p]/norm,(t,c,norm)

def evaluate(idx,G,z,D,base):
    gz=z*G
    return np.minimum(D,base+gz[:,idx].sum(axis=2)).T
def best(scores, eligible=None):
    s = np.asarray(scores)
    ok = np.isfinite(s) if eligible is None else np.isfinite(s) & eligible
    if not np.any(ok):
        return None
    return int(np.flatnonzero(ok & (s >= s[ok].max() - 1e-10))[0])

def tail(loss, beta=.20):
    k = max(1, ceil(beta * loss.shape[1]))
    return np.partition(loss, -k, axis=1)[:, -k:].mean(axis=1)

def tv_value(f, p, radius):
    """Worst mean in a total-variation ball on the same support."""
    remaining = radius
    value = float(f @ p)
    m = f.min()
    for j in np.argsort(f)[::-1]:
        if remaining <= 0 or f[j] == m:
            break
        take = min(remaining, p[j])
        value -= take*(f[j]-m)
        remaining -= take
    return value
