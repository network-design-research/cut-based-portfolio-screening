"""Rebuild the archived relation panels from the provider's annual HS12 V202601 files."""
from pathlib import Path
import argparse
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def rebuild(source,out):
    out.mkdir(parents=True,exist_ok=True)
    keys=pd.concat([pd.read_csv(ROOT/f'data/preparation/{c}_keys.csv.gz').assign(cohort=c) for c in ('primary','replication')],ignore_index=True)
    products=set(keys.hs6)
    result=[]
    for y in range(2015,2025):
        files=list(source.rglob(f'BACI_HS12_Y{y}_V202601.csv'))
        if len(files)!=1:raise ValueError(f'Expected one V202601 annual file for {y}')
        frames=[]
        for part in pd.read_csv(files[0],usecols=['i','j','k','v'],chunksize=600000):
            q=part[part.k.isin(products)]
            if not q.empty:frames.append(q)
        a=pd.concat(frames).rename(columns={'k':'hs6','v':'reported'})
        totals=a.groupby('hs6').reported.sum()
        q=keys[keys.year.eq(y)].merge(a,how='left',on=['hs6','i','j'],validate='one_to_one')
        q['value']=q.reported.fillna(0.).where(q.active.astype(bool),0.)
        q['full_product_value']=q.hs6.map(totals)
        q['value']=q.value.where(q.i.ne(-1),(q.full_product_value-q.groupby('hs6').value.transform('sum')).clip(lower=0.))
        assert q.full_product_value.notna().all() and (q.value.gt(0)==q.active.astype(bool)).all()
        result.append(q.drop(columns='reported'))
    v=pd.concat(result,ignore_index=True)
    for c,df in v.groupby('cohort'):
        df.drop(columns='cohort').to_csv(out/(c+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('--output',type=Path,default=ROOT/'output/panels')
    args=ap.parse_args();rebuild(args.source,args.output)
