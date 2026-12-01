"""Reproduce means and paired intervals from product-year coverage ratios."""
import csv, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
p=root.parent/'data/external'
def records(f):
    with (p/(f+'.csv')).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def check(a,b,tol=1e-9):
    assert abs(float(a)-float(b))<=tol,(a,b)
def matrix(d):
    return np.array([[d[h][y] for y in sorted(d[h])] for h in sorted(d)])
def boot(d):
    rng=np.random.default_rng(20261123); n=len(d)
    return np.concatenate([d[rng.integers(n,size=(500,n))].mean(1) for _ in range(20)])
cs={int(h):q for h,q in json.loads((p/'candidates.json').read_bytes()).items()}
frozen={(int(r['hs6']),r['method']):tuple(map(int,r['countries'].split('|'))) for r in records('frozen_policies')}
assert len(frozen)==1800 and len(cs)==200
scores=defaultdict(lambda: defaultdict(dict)); observed=defaultdict(lambda: defaultdict(dict))
for r in records('coverage'):
    h=int(r['hs6']); src=r['source']; y=int(r['year']); m=r['method']; k=src,m
    sel=frozen[h,m]
    assert len(set(sel))==3 and set(sel)<=set(cs[h])
    pct=float(r['coverage_pct'])
    assert y not in scores[k][h] and 0<=pct<=100+1e-12
    obs=r['selected_all_observed']=='True'
    scores[k][h][y]=pct;observed[k][h][y]=obs
assert len(scores)==18
for (src,m),v in scores.items():
    years={2021,2022,2023,2024} if src=='Comtrade' else {2021,2022}
    assert set(v)==set(cs) and all(set(x)==years for x in v.values())
summary={}
for r in records('external_results'):
    src,m=r['source'],r['method']; M=matrix(scores[src,m])
    assert M.shape[0]==int(r['n_products'])==200
    for a,v in [('mean_pct',M.mean()),('worst_year_pct',M.mean(0).min()),('mean_product_min_pct',M.min(1).mean())]:check(r[a],v)
    summary.setdefault(m,{})[src]=[M.mean(),M.mean(0).min()]
for r in records('annual'):
    vals=[ys[int(r['year'])] for ys in scores[r['source'],r['method']].values()]
    check(np.mean(vals),r['mean_pct'])
paired={}
for r in records('paired_intervals'):
    s,m,scope=r['source'],r['baseline'],r['scope']
    hs=[h for h in sorted(cs) if scope=='recorded_support' or all(observed[s,'budget'][h].values()) and all(observed[s,m][h].values())]
    a=matrix({h:scores[s,'budget'][h] for h in hs});b=matrix({h:scores[s,m][h] for h in hs})
    assert len(hs)==int(r['n'])
    d=(a-b).mean(1);q=boot(d);lo,hi=np.quantile(q,[.025,.975])
    for field,val in [('ours_pct',a.mean()),('baseline_pct',b.mean()),('delta_pp',d.mean()),('low95_pp',lo),('high95_pp',hi)]:check(r[field],val)
    if m=='expected_capacity':paired[(s,scope)]=d
adjusted={}
for r in records('two_source_adjusted'):
    s=r['source'];d=paired[s,'recorded_support'];lo,hi=np.quantile(boot(d),[.0125,.9875])
    for field,val in [('delta_pp',d.mean()),('low97_5',lo),('high97_5',hi)]:check(r[field],val)
    adjusted[s]=[round(d.mean(),6),round(lo,6),round(hi,6)]
assert [len(records(k)) for k in ('coverage','external_results','annual','paired_intervals','two_source_adjusted')]==[10800,18,54,32,2]
print('PASS: 10,800 product-year scores; 18 policy/source summaries; 54 annual means; 32 paired 95% intervals; two adjusted intervals.')
print('CPS minus expected capacity (pp):',adjusted)
