"""Verify external coverage and the separately fitted Comtrade market using provider files."""
from pathlib import Path
import argparse,hashlib,itertools,json,sys
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from baci import build_training_instance,build_actual_instance,pos_mean,scenario_draws
from verify_panels import cfg,describe
def read(p):return json.loads(p.read_bytes())
def main(folder,tiva):
    src=ROOT/'data/external';market=ROOT/'data/profiling/Comtrade'
    raw=read(src/'source.json')['source_file_sha256'];meta=read(market/'training_manifest.json')
    raw.update({v['file']:v['sha256'] for v in meta['training_raw'].values()})
    def check(path):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=raw[path.name]:raise ValueError(f'Unexpected source release: {path.name}')
    check(tiva);o=pd.read_csv(tiva)
    o=o[(o.IMPORTING_AREA=='USA')&(o.EXPORTING_AREA=='W')&(o.EXPORTING_ACTIVITY=='_T')&(o.MEASURE=='IMGRVA')&(o.UNIT_MEASURE=='USD')]
    assert not o.duplicated(['TIME_PERIOD','VALUE_ADDED_SOURCE_AREA']).any()
    values=o.set_index(['TIME_PERIOD','VALUE_ADDED_SOURCE_AREA']).OBS_VALUE.to_dict()
    panels=[];bil={}
    for y in range(2015,2025):
        p=folder/f'TradeData_{y}.csv';check(p)
        f=pd.read_csv(p,usecols=['refYear','flowCode','cmdCode','partner2Code','customsCode','motCode','primaryValue','reporterCode','partnerCode','reporterISO','partnerISO'],encoding='latin1',index_col=False)
        assert ((f.refYear==y)&(f.flowCode=='X')&(f.cmdCode=='TOTAL')&(f.motCode==0)&(f.customsCode=='C00')&(f.partner2Code==0)).all()
        assert not f.duplicated(['reporterCode','partnerCode']).any()
        bil[y]=f.set_index(['reporterISO','partnerISO']).primaryValue.to_dict()
        good=lambda s:s.str.fullmatch('[A-Z]{3}|S19',na=False)
        f=f[good(f.reporterISO)&good(f.partnerISO)&f.reporterCode.ne(f.partnerCode)].rename(columns={'reporterCode':'i','partnerCode':'j','primaryValue':'value','refYear':'year'}).copy()
        f['active']=f.value.gt(0).astype(int);f['full_product_value']=f.value.sum();panels.append(f)
    cs=read(src/'candidates.json'); codes=pd.read_csv(src/'country_codes.csv',keep_default_na=False).set_index('country').iso.to_dict()
    frozen={(r.hs6,r.method):[int(v) for v in r.countries.split('|')] for r in pd.read_csv(src/'frozen_policies.csv').itertuples()}
    support={}
    for j,iso in codes.items():
        for y in range(2021,2025):
            v=bil[y];a=v.get(('CHN',iso));b=v.get((iso,'USA'))
            support['Comtrade',y,j]=(min(a,b),True) if a is not None and b is not None else (0.,False)
        for y in [2021,2022]:support['TiVA_W',y,j]=(values.get((y,iso),0.),(y,iso) in values)
    for r in pd.read_csv(src/'coverage.csv').itertuples():
        s=lambda j:support[r.source,r.year,j];v=[s(j) for j in frozen[r.hs6,r.method]]
        den=sum(sorted([s(j)[0] for j in cs[str(r.hs6)]],reverse=True)[:3])
        assert abs(100*sum(x[0] for x in v)/den-r.coverage_pct)<1e-8 and all(x[1] for x in v)==r.selected_all_observed,(r.hs6,r.source,r.year)
    print('External coverage verified from source: 10800 product-years and policy combinations.')
    df=pd.concat(panels).sort_values(['year','i','j']);tr=df[df.year.le(2020)]
    ins,mp,scale,stable=build_training_instance(tr,cfg);rev={v:k for k,v in mp.items()}
    acts,left,right,b,D=describe(ins,mp);c=[rev[j] for j in acts];vv=tr.set_index(['i','j','year']).value
    w=2.**((np.arange(6)-5)/2)
    def means(pairs):return pos_mean(np.array([[vv.get((i,j,y),0.)/scale for y in range(2015,2021)] for i,j in pairs]),w)
    wx=means([(156,j) for j in c]);g=np.minimum(wx,means([(j,842) for j in c])*[ins.base_capacity.get(e,0)>0 for e in right])
    z=[[draw.get(e,False) for e in left] for draw in scenario_draws(ins,ins.estimated_activation_probability,512,meta['seed'])]
    with np.load(market/'training.npz') as cache:
        for k,v in [('c',c),('g',g),('wx',wx),('z',z),('b',b),('D',D)]:np.testing.assert_allclose(cache[k],v,rtol=1e-12,atol=1e-12)
    for r in read(market/'annual.json'):
        y=r['year'];a,draw=build_actual_instance(df[df.year.eq(y)],y,ins,mp,scale,stable)
        _,le,ri,b,D=describe(a,mp);g={j:min(a.candidate_capacity.get(x,0)*draw.get(x,False),a.base_capacity.get(t,0)) for j,x,t in zip(c,le,ri)}
        partners=read(market/f"arm_{r['arm']}.json")['partners']
        np.testing.assert_allclose(100*min(1,(b+sum(g[j] for j in partners))/D),r['service_pct'],atol=1e-9)
    print('Comtrade training network and 32 frozen annual services verified.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comtrade',type=Path,required=True);p.add_argument('--tiva',type=Path,required=True)
    a=p.parse_args();main(a.comtrade,a.tiva)
