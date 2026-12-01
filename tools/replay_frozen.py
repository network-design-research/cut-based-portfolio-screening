"""Check all holdout service scores and repeat the six disruption comparisons."""
import sys,json,csv,argparse
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/'data';sys.path.insert(0,str(D.parent/'code'))
from shocks import probs,mask
def load(p):return json.loads((D/p).read_bytes())
def rows(p):
    with (D/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run(limit):
    frozen={(int(r['hs6']),'CPS' if r['method']=='budget' else r['method']):[int(x) for x in r['countries'].split('|')] for r in rows('external/frozen_policies.csv')}
    annual={(int(r['hs6']),int(r['year']),r['method']):float(r['service_pct']) for r in rows('products/annual_service.csv')}
    env=load('products/annual_networks.json');stress=load('products/stress_inputs.json');archive=load('stress/six_settings.json')
    for i,h in enumerate(archive['product_order'][:limit]):
        e=env[str(h)];c=e['candidates'];m=archive['methods']
        idx=[np.array([c.index(j) for j in frozen[h,k]]) for k in m];yenv=np.array(e['years'])
        for j,y in enumerate(archive['years']):
            b=yenv[j,0];g=yenv[j,1:]
            for k,ii in zip(m,idx):
                if k!='expected_capacity':np.testing.assert_allclose(100*min(1.,b+g[ii].sum()),annual[h,y,k],atol=1e-9)
            for t,(p,s) in enumerate(archive['settings']):
                pr=probs(np.asarray(stress[str(h)]['downside']),p)
                z=mask(np.random.default_rng(2026080937+100000*h+1000*y+10*(t//2)+s),8192,pr,s)
                for a,ii in enumerate(idx):
                    service=np.minimum(1.,b+z[:,ii]@g[ii])
                    short=np.maximum(0.,1-service);k=1639
                    val=100*(service.mean()-.15*np.partition(short,len(short)-k)[-k:].mean())
                    np.testing.assert_allclose(val,archive['values'][i][j][t][a],rtol=0,atol=1e-9)
    print('Frozen portfolios verified for',len(archive['product_order'][:limit]),'products.')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--limit',type=int);run(ap.parse_args().limit)
