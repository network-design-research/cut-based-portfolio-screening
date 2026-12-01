"""Measure fresh RSS traces in isolated processes. Do not mix these traces with the archived timings."""
import os,sys,csv,json,hashlib,itertools,time,threading,gc,subprocess,shutil,gzip,struct,argparse
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def worker(m,market):
    import psutil,numpy as np
    sys.path.insert(0,str(ROOT/'code'))
    from trade import budget
    from policies import select
    ct=market=='Comtrade';files=[D/'profiling/Comtrade/training.npz'] if ct else sorted((D/'products/primary').glob('*.npz'))
    if ct:want={0:read(D/'profiling/Comtrade'/f'arm_{m}.json')['partners']}
    elif m=='CPS':want={r['hs']:r['partners'] for r in read(D/'search/primary_solutions.json')}
    else:want={r['hs']:r['countries'][0] for r in read(D/'policies'/f'{m}.json')['rows']}
    work=[]
    for f in files:
        with np.load(f) as a:
            g=a['g'];work.append((0 if ct else int(f.stem),g,a['z'],float(a['b']),float(a['D']),a['c'],a['wx'],np.array(list(itertools.combinations(range(len(g)),3)))))
    proc=psutil.Process();gc.collect();print('READY',flush=True);assert input()=='GO'
    marks=[];picks=[]
    def snap():marks.append((time.perf_counter_ns(),proc.memory_info().rss))
    snap()
    for h,g,z,b,d,c,wx,ix in work:
        for _ in range(8 if ct else 1):
            p=budget(g,z,b,d,ix)[0] if m=='CPS' else ix[select(m,g,z,b,d,ix,{'wx':wx,'acts':c})]
            picks.append((h,c[list(p)].tolist()));snap()
    assert all(sorted(p)==sorted(want[h]) for h,p in picks)
    print(json.dumps(dict(marks=marks,partners=picks[0][1],calls=len(picks))),flush=True)
def collect(m,market,out):
    import psutil
    proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',m,market],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        if proc.stdout.readline().strip()!='READY':raise RuntimeError('Worker could not initialize')
        ps=psutil.Process(proc.pid);samples=[];lines=[];first=(time.perf_counter_ns(),ps.memory_info().rss)
        reader=threading.Thread(target=lambda:lines.append(proc.stdout.readline()));reader.start()
        proc.stdin.write('GO\n');proc.stdin.flush()
        while reader.is_alive():
            try:samples.append((time.perf_counter_ns(),ps.memory_info().rss))
            except psutil.NoSuchProcess:break
            time.sleep(.002 if market=='BACI' else .0005)
        reader.join()
        if proc.wait()!=0:raise RuntimeError('Profiling worker failed')
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    data=json.loads(lines[0]);marks=data['marks'];tstart=first[0] if market=='BACI' else marks[0][0];end=marks[-1][0]
    pts=sorted({t:v for t,v in [first,*samples,*marks] if tstart<=t<=end}.items());pts=[(t-tstart,v) for t,v in pts]
    path=out/'traces'/m;path.mkdir(exist_ok=True,parents=True)
    if market=='BACI':
        f=path/'samples.u64le.gz';f.write_bytes(gzip.compress(b''.join(struct.pack('<QQ',*q) for q in pts),mtime=0))
        r={'samples_raw':len(pts),'worker_end_rel_ns':end-tstart,'sha256':digest(f),'products':200};f=path/'verified.json'
    else:
        src=out/'Comtrade';r={'arm':m,'samples':pts,'partners':data['partners'],'verified_calls':data['calls'],'input_sha256':digest(src/'training.npz'),'original_record_sha256':digest(src/f'arm_{m}.json')};f=path/'comtrade.json'
    f.write_text(json.dumps(r),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--worker',nargs=2,help=argparse.SUPPRESS);ap.add_argument('--out',type=Path,default=ROOT/'output'/('profiles_'+str(time.time_ns())));a=ap.parse_args()
    if a.worker:worker(*a.worker)
    else:
        a.out.mkdir(parents=True,exist_ok=False);shutil.copytree(D/'profiling/Comtrade',a.out/'Comtrade')
        for f in sorted((a.out/'Comtrade').glob('arm_*.json')):
            m=f.stem[4:]
            for ds in ('BACI','Comtrade'):collect(m,ds,a.out)
        subprocess.run([sys.executable,'-B',str(ROOT/'code/fig4.py'),'--records',str(a.out),'--out',str(a.out)],check=True)
        print('Fresh profiles:',a.out)
