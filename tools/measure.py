"""Make a fresh selection-time and RSS measurement; archived records are never overwritten."""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,itertools,threading,time,gc
from pathlib import Path
import numpy as np,psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from policies import select
from trade import budget
def main(arm,market):
    d=ROOT/'data'; ct=market=='comtrade'
    solver=arm in ('B8','B9','B10','FULL')
    cohort='replication' if market=='replication' else 'primary'
    if solver and market!='replication':raise ValueError('Use --market replication for exact solvers.')
    if market=='replication' and not solver and not arm=='CPS':raise ValueError('Policy comparison uses the primary cohort.')
    if solver:
        from trade_ip import Trade
        lock={r['hs']:r for r in json.loads((d/'solvers'/f'{arm}.json').read_bytes())['rows']}
    files=[d/'profiling/Comtrade/training.npz'] if ct else sorted((d/'products'/cohort).glob('*.npz'))
    inputs=[]
    for i in files:
        with np.load(i) as q:
            g,z,b,D,c=q['g'],q['z'],float(q['b']),float(q['D']),q['c']
            ix=np.array(list(itertools.combinations(range(len(c)),3)))
            inputs.append((0 if ct else int(i.stem),g,z,b,D,c,ix,q['wx'] if 'wx' in q else None))
    if ct:
        f=json.loads((d/'profiling/Comtrade'/f'arm_{arm}.json').read_bytes());want={0:f['partners']}
    elif not solver and arm=='CPS':want={r['hs']:r['partners'] for r in json.loads((d/'search'/f'{cohort}_solutions.json').read_bytes())}
    elif not solver:want={r['hs']:r['countries'][0] for r in json.loads((d/'policies'/f'{arm}.json').read_bytes())['rows']}
    proc=psutil.Process();gc.collect();points=[];stop=threading.Event()
    def snap():points.append((time.perf_counter_ns(),proc.memory_info().rss))
    def monitor():
        while not stop.wait(.002):snap()
    # A fresh process is used for each invocation. Boundary snapshots complement periodic samples.
    snap();th=threading.Thread(target=monitor,daemon=True);th.start();records=[]
    try:
        for h,g,z,b,D,c,ix,wx in inputs:
            for rep in range(8 if ct else 1):
                t=time.perf_counter_ns()
                if solver:r=Trade().run(g,z,b,D,arm)
                elif arm=='CPS':p=budget(g,z,b,D,ix)[0]
                else:p=ix[select(arm,g,z,b,D,ix,{'wx':wx,'acts':c})]
                ms=(time.perf_counter_ns()-t)/1e6;snap()
                if solver:assert r['ok'] and abs(r['obj']-lock[h]['obj'])<=2e-6
                else:assert sorted(c[list(p)])==sorted(want[h])
                if not ct or rep:records.append([h,rep,ms])
    finally:stop.set();th.join()
    points.sort();start=points[0][0];rss=points[0][1];out=ROOT/'output'/'measurements';out.mkdir(parents=True,exist_ok=True)
    file=out/f'{market}_{arm}_{time.time_ns()}.json'
    file.write_text(json.dumps(dict(method=arm,market=market,clock='perf_counter_ns',times_ms=records,samples_ns_bytes=[[t-start,m] for t,m in points],initial_rss_bytes=rss,peak_rss_bytes=max(m for t,m in points))),encoding='utf8')
    print(file.name,'median ms:',np.median([v[-1] for v in records]))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--method',required=True);a.add_argument('--market',choices=['baci','comtrade','replication'],required=True)
    args=a.parse_args();main(args.method,args.market)
