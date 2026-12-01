"""Rebuild the product populations, the training arrays and annual trade service."""
from pathlib import Path
import argparse,json,itertools,csv
import numpy as np
import pandas as pd
from baci import (CHINA,USA,pos_mean,select_products,build_training_instance,
                  build_actual_instance,scenario_draws)
ROOT=Path(__file__).resolve().parents[1]/'data'
def read(p):return json.loads(p.read_bytes())
cfg=dict(train_years=list(range(2015,2021)),country_width=14,network_hops=2,
         stable_min_active_years=5,direct_china_us_survival=.75,action_budget=3)
def describe(instance,mp):
    w=instance.width;acts=list(instance.action_candidates)
    left=[(mp[CHINA],w+j) for j in acts];right=[(w+j,2*w+mp[USA]) for j in acts]
    base=sum(min(instance.base_capacity.get((mp[CHINA],w+j),0),instance.base_capacity.get((w+j,2*w+mp[USA]),0)) for j in range(w))
    target=min(sum(k for (u,_),k in instance.base_capacity.items() if u==instance.source),
               sum(k for (_,v),k in instance.base_capacity.items() if v==instance.sink))
    return acts,left,right,base,target
def run(limit=None,panels=None):
    a=ROOT/'preparation';rank=select_products(pd.read_csv(a/'ranking_inputs.csv'),pd.read_csv(a/'eligible_products.csv'),400).hs6.tolist()
    panels=Path(panels) if panels else ROOT.parent/'output'/'panels'
    annual=pd.read_csv(ROOT/'products/annual_service.csv')
    stress=read(ROOT/'products/stress_inputs.json')
    with (ROOT/'external/frozen_policies.csv').open(encoding='utf-8-sig') as f:
        expected={int(r['hs6']):sorted(map(int,r['countries'].split('|'))) for r in csv.DictReader(f) if r['method']=='expected_capacity'}
    for c,pop in [('primary',rank[:200]),('replication',rank[200:])]:
        panel=pd.read_csv(panels/(c+'.csv.gz'),float_precision='round_trip')
        assert set(pop)==set(panel.hs6)=={int(p.stem) for p in (ROOT/'products'/c).glob('*.npz')}
        if c=='primary':
            choices={p.stem:{r['hs']:r['countries'][0] for r in read(p)['rows']} for p in (ROOT/'policies').glob('b*.json')}
            choices['CPS']={r['hs']:r['partners'] for r in read(ROOT/'search/primary_solutions.json')}
        for h,df in panel[panel.hs6.isin(sorted(pop)[:limit])].groupby('hs6',sort=True):
            tr=df[df.year.between(2015,2020)];ins,mp,scale,stable=build_training_instance(tr,cfg)
            acts,left,right,b,D=describe(ins,mp);rev={v:k for k,v in mp.items()};codes=[rev[j] for j in acts]
            vv=tr.set_index(['i','j','year']).value
            legs=lambda pairs:np.array([[vv.get((i,j,y),0.)/scale for y in cfg['train_years']] for i,j in pairs])
            wx=2.**((np.arange(6)-5)/2)
            l=pos_mean(legs([(CHINA,j) for j in codes]),wx)
            r=pos_mean(legs([(j,USA) for j in codes]),wx)*np.array([ins.base_capacity.get(e,0)>0 for e in right])
            z=np.array([[s.get(e,False) for e in left] for s in scenario_draws(ins,ins.estimated_activation_probability,512,2026072501+10000*int(h))],np.uint8)
            with np.load(ROOT/'products'/c/f'{h:06d}.npz') as cached:
                for k,val in [('g',np.minimum(l,r)),('b',b),('D',D),('z',z),('c',codes)]:
                    np.testing.assert_allclose(cached[k],val,rtol=2e-14,atol=1e-13)
                if c=='primary':np.testing.assert_allclose(cached['wx'],l,rtol=2e-14,atol=1e-13)
            if c!='primary':continue
            eg=np.array([min(ins.candidate_capacity.get(x,0)*ins.estimated_activation_probability.get(x,0),
                              ins.base_capacity.get(t,0)) for x,t in zip(left,right)])
            combinations=list(itertools.combinations(range(len(acts)),3))
            objective=np.minimum(D,b+eg[np.asarray(combinations)].sum(1))
            chosen=combinations[np.flatnonzero(objective>=objective.max()-1e-10)[0]]
            assert sorted(codes[j] for j in chosen)==expected[h],('expected capacity',h)
            risks=stress[str(h)]; pp=sorted(choices['CPS'][h])
            raw=np.array([[min(vv.get((CHINA,j,y),0),vv.get((j,USA,y),0)) for j in codes] for y in cfg['train_years']])
            np.testing.assert_allclose(risks['downside'],np.mean(np.maximum(0.,-np.diff(np.log1p(raw),axis=0))**2,axis=0)**.5,atol=1e-12)
            for yi,y in enumerate(range(2021,2025)):
                inst,draw=build_actual_instance(df[df.year==y],y,ins,mp,scale,stable)
                _,le,ri,bh,target=describe(inst,mp)
                gains={j:min(inst.candidate_capacity.get(x,0)*draw.get(x,False),inst.base_capacity.get(t,0)) for j,x,t in zip(codes,le,ri)}
                def service(sel):return min(1,(bh+sum(gains[j] for j in sel))/target)
                obs=annual[(annual.hs6==h)&(annual.year==y)].set_index('method').service_pct
                for label,byprod in choices.items():np.testing.assert_allclose(service(byprod[h])*100,obs[label],atol=1e-9)
                lut=[service([j for k,j in enumerate(pp) if mask&(1<<k)]) for mask in range(8)]
                np.testing.assert_allclose(lut,risks['annual_service'][yi],atol=1e-10)
        print(c,'input and selection-cohort checks passed.')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--limit',type=int)
    ap.add_argument('--panels',type=Path,help='Directory with primary.csv.gz and replication.csv.gz')
    args=ap.parse_args();run(args.limit,args.panels)
