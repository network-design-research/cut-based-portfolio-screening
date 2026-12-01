"""Projected shared-budget certificates for the finite integer coverage benchmark."""
import math,time,warnings
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csr_matrix,eye,hstack,vstack
Q=1024

class Project:
    def __init__(self,engine,warm):
        self.e=engine; o=self.o=engine.o
        self.n,self.m,self.B,self.k=o.n,o.m,o.B,o.tail
        a=Fraction(str(o.net.risk_aversion)); self.u,self.v=a.numerator,a.denominator
        self.D=int(o.net.target);assert self.D==o.net.target and self.u>=0
        self.scale=self.n*self.v*self.k
        self.step=math.gcd(self.v*self.k,self.n*self.u)
        cap=o.b+o.w
        ub=np.minimum(cap[:,o.u==o.s].sum(axis=1),cap[:,o.v==o.t].sum(axis=1)).astype(int)
        self.targets=[[(int(z),np.zeros(o.m,dtype=np.int32))] for z in ub]
        cnt,c,f,cuts=o.information(warm)
        for i in range(o.n): self.targets[i].append(o.row(i,cnt[i],c[i],cuts[i],True))
        self.L=int(self.score(f));self.seen={warm}
        self.lp=0;self.enumerated=0;self.exact=0;self.pool_size=None;self.lp_s=self.pool_s=0.
        self.check=None
    def score(self,f):
        loss=np.maximum(0,self.D-f)
        return self.v*self.k*f.sum(axis=0,dtype=np.int64)-self.u*self.n*np.partition(loss,self.n-self.k,axis=0)[-self.k:].sum(axis=0,dtype=np.int64)
    def packed(self):
        rows=[r for group in self.targets for r in group]
        starts=np.cumsum([0]+[len(g) for g in self.targets[:-1]])
        b=np.array([r[0] for r in rows],dtype=np.int64)
        K=np.array([r[1] for r in rows],dtype=np.int64)
        return starts,b,K
    def relax(self,pack,remain):
        starts,b,K=pack; n,m=self.n,self.m;R=len(b)
        ids=np.repeat(np.arange(n),np.diff(np.r_[starts,R]))
        Y=csr_matrix((np.ones(R),(np.arange(R),ids)),shape=(R,n))
        A=vstack([hstack([-csr_matrix(K),Y,csr_matrix((R,n+1))]),
                  hstack([csr_matrix((n,m)),-eye(n),-np.ones((n,1)),-eye(n)])],format="csr")
        obj=np.r_[np.zeros(m),np.full(n,-1/n),self.u/self.v,np.full(n,self.u/(self.v*self.k))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",OptimizeWarning)
            r=linprog(obj,A_ub=A,b_ub=np.r_[b,np.full(n,-self.D)],A_eq=csr_matrix(np.r_[np.ones(m),np.zeros(2*n+1)][None,:]),b_eq=[self.B],
                      bounds=[(0,1)]*m+[(0,None)]*(2*n+1),method="highs-ds",options={"threads":1,"time_limit":max(.01,min(remain,30))})
        if not r.success:return None
        multipliers=np.maximum(0,-r.ineqlin.marginals)
        # Safe even when returned multipliers are not dual feasible.
        tail=np.zeros(n,dtype=np.int64)
        if self.u:
            raw=np.clip(multipliers[R:]*(self.v*self.k/self.u),0,1)
            tail=np.floor(Q*raw*min(1.,self.k/max(1e-16,raw.sum()))).astype(np.int64)
            assert max(tail)<=Q and min(tail)>=0 and int(tail.sum())<=Q*self.k
        weights=self.v*self.k*Q+self.n*self.u*tail
        W=np.zeros(R,dtype=np.int64)
        for i,(l,h) in enumerate(zip(starts,np.r_[starts[1:],R])):
            a=multipliers[l:h];p=np.zeros(h-l,dtype=np.int64)
            if a.sum()>0:
                p=np.floor(Q*a/a.sum()).astype(np.int64)
                p[np.argmax(a)]+=Q-int(p.sum())
            else:p[0]=Q
            assert min(p)>=0 and p.sum()==Q
            W[l:h]=weights[i]*p
        # Guard every integral product before using int64 BLAS; these
        # magnitudes are small on the specified integer test networks.
        capbound=int(b.max())+self.m*int(K.max())+self.D+1
        if self.n*(self.v*self.k+self.n*self.u)*Q*Q*capbound>=2**61: return None
        beta=int(W@b)-self.n*self.u*Q*self.D*int(tail.sum());g=W@K
        if self.check:self.check(beta,g,self)
        return r.x[:m],beta,g
    def shortlist(self,b,g):
        # Include every portfolio that could yield the next objective
        # lattice value. A truncated enumeration is never a certificate.
        order=sorted(range(self.m),key=lambda j:(-int(g[j]),j))
        gg=[int(g[j]) for j in order]; acc=[0]
        for z in gg:acc.append(z+acc[-1])
        threshold=(self.L+self.step)*Q*Q
        out=[];visits=0
        def visit(idx,left,value,p):
            nonlocal visits
            visits+=1
            if visits>30000 or len(out)>1024:return False
            if idx+left>self.m or value+acc[idx+left]-acc[idx]<threshold:return True
            if not left:out.append(tuple(sorted(p)));return len(out)<=1024
            for k in range(idx,self.m-left+1):
                if value+acc[k+left]-acc[k]<threshold:break
                if not visit(k+1,left-1,value+gg[k],p+(order[k],)):return False
            return True
        ok=visit(0,self.B,b,());self.enumerated+=visits
        return out if ok else None
    def pool_best(self,pool,pack):
        starts,b,K=pack; best=self.L;who=None
        for ix in range(0,len(pool),128):
            block=pool[ix:ix+128]
            X=np.zeros((len(block),self.m),dtype=np.int64)
            X[np.arange(len(block))[:,None],np.array(block)]=1
            f=np.minimum.reduceat(b[:,None]+K@X.T,starts,axis=0)
            val=self.score(f);j=int(np.argmax(val))
            if int(val[j])>best:best=int(val[j]);who=block[j]
        return who,best
    def assess(self,p,pack):
        starts,b,K=pack
        approx=np.minimum.reduceat(b+K[:,list(p)].sum(axis=1),starts)
        cnt,c,f,cuts=self.o.information(p);self.exact+=1;self.seen.add(p)
        val=int(self.score(f))
        if val>self.L:
            self.L=val;self.e.best=val/self.scale;self.e.policy_best=p
        assert np.all(f<=approx)
        added=0
        for i in np.flatnonzero(approx>f):
            i=int(i);row=self.o.row(i,cnt[i],c[i],cuts[i],True)
            assert row[0]+sum(int(row[1][j]) for j in p)==f[i]
            if self.e.add([i],*row):self.targets[i].append(row);added+=1
        return added
    def run(self,clock,end,lponly=False):
        pool=None;proof=None
        for _ in range(20):
            if time.monotonic()>=end-.1:break
            pack=self.packed()
            if pool is None:
                if self.lp>=6:break
                t=time.perf_counter();rr=self.relax(pack,end-time.monotonic());self.lp+=1;self.lp_s+=time.perf_counter()-t
                if rr is None:break
                x,b,g=rr
                if not lponly:
                    t=time.perf_counter();pool=self.shortlist(b,g);self.pool_s+=time.perf_counter()-t
                    if pool is not None:self.pool_size=len(pool)
                if pool is None:
                    p=tuple(sorted(sorted(range(self.m),key=lambda j:(-x[j],-int(g[j]),j))[:self.B]))
                    if p in self.seen or not self.assess(p,pack):break
                    continue
            t=time.perf_counter();p,ub=self.pool_best(pool,pack);self.pool_s+=time.perf_counter()-t
            if p is None:proof="budget";break
            added=self.assess(p,pack)
            if self.L>=ub:proof="budget";break
            if not added:raise ArithmeticError("uncut optimistic portfolio")
        if proof:
            e=self.e;res=dict(status="CERTIFIED",objective=self.L/self.scale,upper_bound=self.L/self.scale,gap_pct=0.,policy=list(e.policy_best),cut_rows=e.added,flow_calls=self.o.calls,master_solves=0)
        else:
            res=self.e.run(clock,end-clock);proof="SCIP"
        return dict(res,proof=proof,lp_rounds=self.lp,lp_s=self.lp_s,pool_s=self.pool_s,pool_nodes=self.enumerated,pool_size=self.pool_size,candidate_evals=self.exact)
