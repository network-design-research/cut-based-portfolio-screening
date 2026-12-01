"""Availability calibration and outage sampling."""
import numpy as np
def probs(d,mean):
    s=-(d-d.mean())/d.std() if d.std()>1e-12 else np.zeros(len(d));l,r=-40.,40.
    for _ in range(65):
        h=(l+r)/2
        if np.mean(1/(1+np.exp(-h-s)))<mean:l=h
        else:r=h
    return 1/(1+np.exp(-(l+r)/2-s))

def mask(rng,n,p,corr):
    u=rng.random((n,len(p)))
    if corr:u=np.where(rng.random(u.shape)<.5,rng.random((n,1)),u)
    return (u<p).astype(np.uint8)
