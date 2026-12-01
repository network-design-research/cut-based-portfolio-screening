"""Reproduce the numerical exhibits in Cut-based portfolio screening for risk-averse network design."""
from pathlib import Path
import os,sys,argparse,hashlib,json,csv,itertools,subprocess,time
from collections import defaultdict
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
ROOT=Path(__file__).resolve().parent
CODE=ROOT/'code';DATA=ROOT/'data';OUT=ROOT/'output'
sys.path.insert(0,str(CODE))
import numpy as np

ARMS={'CPS':'CPS','b1_partitioned_cvar':'Partitioned CVaR','b2_minimax_regret':'Minimax regret',
      'b3_wasserstein':'Type-1 Wasserstein','b5_support_maximin':'Support maximin',
      'b7_conditional_tv':'Conditional total variation','b11_winf_one_flip':'One-flip Wasserstein',
      'b12_robust_satisficing':'Robust satisficing'}
SOLVERS={'Budget':'CPS','B9':'Single-tree Benders','FULL':'Extensive MILP','B8':'Pareto-oriented multicut Benders','B10':'Clustered Benders'}
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(name,header,rr):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as h:
        w=csv.writer(h);w.writerow(header);w.writerows(rr)
def close(x,y,eps=1e-8):
    if not np.allclose(x,y,rtol=0,atol=eps):raise ValueError(f'Numerical mismatch: {np.asarray(x).shape}, max discrepancy {np.max(np.abs(np.array(x)-np.array(y)))}')
def integrity():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError(name)
def tables():
    ref={c:read(DATA/'search'/(c+'_solutions.json')) for c in ('primary','replication')}
    assert len(set(r['hs'] for r in ref['primary']+ref['replication']))==400
    batches={a:read(DATA/'solvers'/(a+'.json')) for a in SOLVERS}
    base={r['hs']:r['ms'] for r in batches['Budget']['rows']}
    objective={r['hs']:r['enum_objective'] for r in ref['replication']}
    t=[]
    for a,d in batches.items():
        rr=d['rows'];assert len(rr)==len(set(r['hs'] for r in rr))==200 and all(r['ok'] for r in rr)
        for r in rr:close(r['obj'],objective[r['hs']],2e-6)
        ratios=[r['ms']/base[r['hs']] for r in rr]
        t.append([SOLVERS[a],len(rr),np.median([r['ms'] for r in rr]),*np.quantile(ratios,[.25,.5,.75]),d['peak_RSS_MiB']])
    save('table05',['method','certified','median_ms','speedup_q25','speedup_median','speedup_q75','batch_peak_mib'],t)
    # Table 1 repeats the subset of Table 5 corresponding to its three method columns.
    order=('Pareto-oriented multicut Benders','Single-tree Benders','CPS')
    save('table01',['method','median_ms_per_product','batch_peak_mib'],
         [[name,r[2],r[-1]] for name in order for r in t if r[0]==name])
    import shutil
    for i in (2,3,4):
        f=f'table{i:02d}.csv'
        shutil.copyfile(ROOT/'settings'/f,OUT/f)
    a=rows(DATA/'search/trade_ablation.csv');t=[]
    for c,expected in [('primary',4369),('replication',4709)]:
        for method in ('no_filter','no_cap','no_tail','full'):
            rr=[r for r in a if r['cohort']==c and r['arm']==method];assert len(rr)==200
            e=sum(int(r['exactly_evaluated']) for r in rr);p=sum(int(r['feasible']) for r in rr)
            if method=='full':assert e==expected
            t.append([c,method,p,e,100*(1-e/p)])
    save('table06',['cohort','bound','feasible','evaluated','skipped_pct'],t)
    for b,id in [('ablation','07'),('factorial','08')]:
        groups=defaultdict(dict); t=[]
        for f in (DATA/'search'/b).glob('*.result.json'):
            r=read(f);g=(r['params']['actions'],r['params']['budget'],r['params']['scenarios']) if b=='ablation' else (int(r['barrier']),int(r['conflict']))
            groups[g].setdefault(r['arm'],{})[r['seed']]=r
        for g,arms in sorted(groups.items()):
            for name,rr in arms.items():
                assert len(rr)==10 and all(z['result']['status']=='CERTIFIED' for z in rr.values())
                for k,z in rr.items():close(z['result']['objective'],arms['CPS'][k]['result']['objective'],1e-6)
            c=arms['CPS'];n=arms['NoScreen'];basekey='Fused' if b=='ablation' else 'ExplicitMaster'
            t.append([*g,*[1000*np.median([v['elapsed_s'] for v in arms[k].values()]) for k in (basekey,'NoScreen','CPS')],
                      np.median([n[k]['elapsed_s']/c[k]['elapsed_s'] for k in c]),sum(x['result']['master_solves']==0 for x in c.values())])
        save('table'+id,(['actions','budget','scenarios'] if b=='ablation' else ['high_complementarity','high_conflict'])+
             [basekey+'_median_ms','NoScreen_median_ms','CPS_median_ms','median_paired_speedup','no_integer_master'],t)
    annual=rows(DATA/'products/annual_service.csv');ca=read(DATA/'profiling/Comtrade/annual.json');t=[]
    for arm,label in ARMS.items():
        p=read(DATA/'policies'/(arm+'.json'));q=read(DATA/'profiling/Comtrade'/('arm_'+arm+'.json'))
        u=[float(r['service_pct']) for r in annual if r['method']==arm];v=[r['service_pct'] for r in ca if r['arm']==arm]
        assert len(u)==800 and len(v)==4
        t.append([label,np.mean(u),np.median([r['ms'] for r in p['rows']]),np.mean(v),np.median(q['seven_times_ms'])])
    save('table09',['model','BACI_service_pct','BACI_median_ms','Comtrade_service_pct','Comtrade_median_ms'],t)
    subprocess.run([sys.executable,'-B',str(CODE/'external.py')],check=True)
    rr=rows(DATA/'external/external_results.csv');delta=rows(DATA/'external/two_source_adjusted.csv')
    t=[[q['source'],*[next(x['mean_pct'] for x in rr if x['source']==q['source'] and x['method']==m) for m in ('budget','expected_capacity')],q['delta_pp'],q['low97_5'],q['high97_5']] for q in delta]
    header=['source','CPS','expected_capacity','difference_pp','lower97_5','upper97_5']
    assert {r[0] for r in t}=={'TiVA_W','Comtrade'}
    save('table11',header,[r for r in t if r[0]=='TiVA_W'])
    save('external_comtrade_text',header,[r for r in t if r[0]=='Comtrade'])
    shifts=read(DATA/'stress/six_settings.json')
    arr=np.asarray(shifts['values'])
    assert arr.shape==(200,4,6,9)
    p=arr.mean(axis=1)
    idx=np.random.default_rng(20261123).integers(0,200,(10000,200))
    t=[]
    for j,(availability,common) in enumerate(shifts['settings']):
        a=p[:,j,shifts['methods'].index('CPS')]
        b=p[:,j,shifts['methods'].index('expected_capacity')]
        d=a-b
        t.append([availability,'common shock' if common else 'independent',
                  a.mean(),b.mean(),d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])])
    save('table10',['mean_availability','outages','CPS','expected_capacity','paired_gain','lower95','upper95'],t)
    r=ref['replication'];rat=[s['enumeration_ms']/s['budget_ms'] for s in r]
    print('Enumeration comparison: median paired ratio',round(np.median(rat),2),'; faster on',sum(v>1 for v in rat),'of 200.')
    assert round(np.median(rat),2)==4.30 and sum(v>1 for v in rat)==179

def figures():
    import shutil
    shutil.copyfile(ROOT/'figures/Fig1.pdf',OUT/'Fig1.pdf')
    d=read(DATA/'stress/grid_scores.json');q=read(DATA/'stress/grid_summary.json')
    s=np.array(d['values']);assert s.shape==(200,4,17,2);p=s.mean(1)
    idx=np.random.default_rng(20261123).integers(0,200,(10000,200))
    dist=np.concatenate([p[i].mean(1) for i in np.array_split(idx,50)])
    mu=p.mean(0); low,high=np.quantile(dist,[.025,.975],axis=0)
    ci=np.quantile(dist[:,:,0]-dist[:,:,1],[.025,.975],axis=0)
    for i,r in enumerate(q):
        close(mu[i],[r['independent'],r['common_shock']]);close([low[i,0],high[i,0]],r['independent_ci']);close([low[i,1],high[i,1]],r['common_shock_ci']);close(ci[:,i],r['loss_ci'])
    for n in (2,3,4,5):subprocess.run([sys.executable,'-B',str(CODE/f'fig{n}.py')],check=True)

def trade(which,limit):
    from trade import budget,evaluate,best,tail
    from policies import select
    ab={(r['cohort'],int(r['hs6']),r['arm']):int(r['exactly_evaluated']) for r in rows(DATA/'search/trade_ablation.csv')}
    for cohort in ('primary','replication','Comtrade'):
        ct=cohort=='Comtrade'
        if ct:sets=[(0,DATA/'profiling/Comtrade/training.npz')]
        else:
            records={r['hs']:r for r in read(DATA/'search'/(cohort+'_solutions.json'))}
            sets=[(h,DATA/'products'/cohort/f'{h:06d}.npz') for h in sorted(records)]
        if which=='policies' and cohort=='replication':continue
        if which=='integer' and cohort!='replication':continue
        if which=='ablation' and ct:continue
        wanted={a:{r['hs']:r['countries'][0] for r in read(DATA/'policies'/(a+'.json'))['rows']} for a in ARMS if a!='CPS'} if which=='policies' and not ct else {}
        for h,path in (sets[:limit] if limit else sets):
            with np.load(path,allow_pickle=False) as arr:
                g,z,b,D,c=arr['g'],arr['z'],float(arr['b']),float(arr['D']),arr['c']
                ix=np.array(list(itertools.combinations(range(len(g)),3)))
                if which=='trade':
                    p,v,e,*_=budget(g,z,b,D,ix);f=evaluate(ix,g,z,D,b);j=f.mean(1)-.15*tail(D-f)
                    assert tuple(ix[best(j)])==p;close(v,j.max())
                    ref=read(DATA/'profiling/Comtrade/arm_CPS.json') if ct else records[h]
                    assert sorted(c[list(p)])==sorted(ref['partners']) and e==ref['exact_evaluations' if ct else 'evaluated']
                elif which=='ablation':
                    for mode in ('no_filter','no_tail','no_cap','full'):
                        p,v,n,*_=budget(g,z,b,D,ix,mode)
                        close(v,records[h]['enum_objective'])
                        assert n==ab[cohort,h,mode] and sorted(c[list(p)])==sorted(records[h]['partners'])
                elif which=='policies':
                    for a in wanted or [k for k in ARMS if k!='CPS']:
                        p=select(a,g,z,b,D,ix,{'wx':arr['wx'],'acts':c})
                        ref=read(DATA/'profiling/Comtrade'/('arm_'+a+'.json'))['partners'] if ct else wanted[a][h]
                        assert sorted(c[ix[p]])==sorted(ref),(h,a)
                else:
                    from trade_ip import Trade
                    for a in SOLVERS:
                        if a=='Budget':continue
                        r=Trade().run(g,z,b,D,a);assert r['ok'];close(r['obj'],records[h]['enum_objective'],2e-6)
        print(cohort,which,'verified:',len(sets[:limit] if limit else sets),flush=True)

def shock(limit):
    from shocks import probs,mask
    inputs=read(DATA/'products/stress_inputs.json');scores=read(DATA/'stress/grid_scores.json')
    audit=read(DATA/'stress/simulation.json');n=8192;k=1639;levels=scores['mean_availability_pct'];bits=np.array([1,2,4])
    for i,h in enumerate(scores['product_order'][:limit or None]):
        r=inputs[str(h)]; observed=np.array(scores['values'][i])
        for j,p in enumerate(levels):
            pr=probs(np.array(r['downside']),p/100)
            for y,yr in enumerate(scores['years']):
                for s in (0,1):
                    rng=np.random.default_rng(2026080937+100000*h+1000*yr+10*audit['seed_slots'][str(p)]+s)
                    z=mask(rng,n,pr,s);f=np.array(r['annual_service'][y])[z[:,r['indices']]@bits];loss=np.maximum(0.,1-f)
                    close(100*(f.mean()-.15*np.partition(loss,n-k)[-k:].mean()),observed[y,j,s])
    print('Stress simulation verified:',len(scores['product_order'][:limit or None]),'products.')

def networks(limit):
    from networks import large_layered,barrier_conflict_factorial,normalized,bd_enum
    from flow import max_flow_min_cut
    from risk import exact_risk_objective
    from cps_core import Project,Q
    from cut_oracle import build
    def score(net,p):
        f=[round(max_flow_min_cut(net.node_count,net.edges,net.capacities(i,p),net.source,net.sink)[0]) for i in range(net.scenario_count)]
        return float(exact_risk_objective(f,net.target,net.risk_aversion,net.tail_fraction))
    for kind in ('ablation','factorial','gate'):
        fs=sorted((DATA/'search'/kind).glob('*-CPS.result.json'))
        for path in fs[:limit or None]:
            ref=read(path); seed=ref['seed']
            if kind!='factorial':raw=net=large_layered(seed=seed,capacity_mode='max_coverage',**ref['params'])
            else:raw=barrier_conflict_factorial(seed,high_barrier=ref['barrier'],high_conflict=ref['conflict']);net=normalized(raw)
            if kind=='gate' and seed>=81841:
                from dataclasses import replace
                raw=net=replace(raw,target={81841:90,81842:1,81843:45,81844:72}[seed],
                                risk_aversion={81841:.5,81842:0.,81843:1.25,81844:.25}[seed])
            warm=tuple(ref.get('warm',range(net.budget)))
            truth=None
            if kind in ('factorial','gate'):
                truth={p:score(raw,p) for p in itertools.combinations(range(raw.action_count),raw.budget)}
            for arm in (('CPS',) if kind=='gate' else ('CPS','NoScreen','Fused' if kind=='ablation' else 'ExplicitMaster')):
                t=time.monotonic();engine=build(net,warm,'Fused')
                seconds=int(ref['limit'])
                if arm=='Fused':r=engine.run(t,seconds)
                else:
                    pr=Project(engine,warm)
                    if truth is not None and arm=='CPS':
                        def audit(b,g,proj):
                            for p,v in truth.items():assert b+sum(int(g[j]) for j in p)>=round(v*proj.scale)*Q*Q
                        pr.check=audit
                    r=bd_enum(pr,t,seconds) if arm=='ExplicitMaster' else pr.run(t,t+seconds,lponly=arm=='NoScreen')
                assert r['status']=='CERTIFIED';close(r['objective'],ref['result']['objective']);close(score(raw,tuple(r['policy'])),r['objective'])
        print(kind,'verified:',len(fs[:limit or None]),'networks.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['exhibits','tables','figures','trade','policies','ablation','integer','networks','stress','verify'],nargs='?',default='exhibits')
    ap.add_argument('--limit',type=int,help='First N products per applicable cohort or networks per design (reruns only).')
    a=ap.parse_args()
    if a.limit is not None and a.limit<1:ap.error('limit must be positive')
    if not __debug__:raise RuntimeError('Use ordinary Python, not python -O.')
    integrity();OUT.mkdir(exist_ok=True)
    if a.task in ('tables','exhibits'):tables()
    if a.task in ('figures','exhibits'):figures()
    if a.task in ('trade','policies','ablation','integer'):trade(a.task,a.limit)
    if a.task=='networks':networks(a.limit)
    if a.task=='stress':shock(a.limit)
    print('PASS:',a.task)
