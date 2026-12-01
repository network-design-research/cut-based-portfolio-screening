"""Repeat the CPS/enumeration paired timing on the 200 replication products."""
import sys,os,json,csv,itertools,time,statistics
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'code'))
from trade import budget,evaluate,best,tail
rows=[]
for path in sorted((root/'data/products/replication').glob('*.npz')):
    h=int(path.stem)
    with np.load(path) as zf:
        g,z,b,D=zf['g'],zf['z'],float(zf['b']),float(zf['D'])
    ix=np.array(list(itertools.combinations(range(len(g)),3)));ts=[[],[]]
    for rep in range(3):
        for kind in ((0,1) if (rep+h)%2 else (1,0)):
            t=time.perf_counter_ns()
            if kind==0:
                f=evaluate(ix,g,z,D,b);s=f.mean(1)-.15*tail(D-f);winner=best(s)
            else:p,v,*_=budget(g,z,b,D,ix)
            ts[kind].append((time.perf_counter_ns()-t)/1e6)
        assert tuple(ix[winner])==p and abs(v-s.max())<1e-8
    rows.append([h,*ts[0],*ts[1],statistics.median(ts[0])/statistics.median(ts[1])])
out=root/'output'/'measurements';out.mkdir(parents=True,exist_ok=True);p=out/f'paired_enum_{time.time_ns()}.csv'
with p.open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f);w.writerow(['hs6','enum_ms_1','enum_ms_2','enum_ms_3','CPS_ms_1','CPS_ms_2','CPS_ms_3','paired_ratio']);w.writerows(rows)
print('New run:',len(rows),'products; median paired speedup',np.median([r[-1] for r in rows]))
