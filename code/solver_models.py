"""Three globally valid cut algorithms on the locked max-coverage instances."""
import math, os, sys, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from sklearn.cluster import KMeans
from pyscipopt import Model, Conshdlr, SCIP_RESULT, SCIP_PARAMSETTING, quicksum


class Oracle:
    def __init__(self,net):
        if net.capacity_mode!="max_coverage": raise ValueError("exact coverage instances required")
        self.net=net; self.n=net.scenario_count; self.m=net.action_count; self.B=net.budget
        self.b=np.asarray(net.base,dtype=np.int32)
        k=np.asarray(net.increments,dtype=np.int16)
        self.w=k.max(axis=0)
        if not np.all((k==0)|(k==self.w[None,:,:])): raise ValueError("not uniform-weight coverage")
        self.A=(k>0).astype(np.uint8)
        self.mult=self.A.sum(axis=0,dtype=np.int16)
        self.u,self.v=np.array(net.edges,dtype=np.int32).T
        self.s=net.source;self.t=net.sink;self.V=net.node_count
        self.tail=int(math.ceil(net.tail_fraction*self.n-1e-12))
        self.calls=0
        order=np.lexsort((self.v,self.u))
        if not np.array_equal(order,np.arange(len(order))):raise ValueError("requires sorted benchmark arcs")
        self.ptr=np.r_[0,np.cumsum(np.bincount(self.u,minlength=self.V))].astype(np.int32)
    def cut(self,cap,core=None):
        self.calls+=1
        # Primary integer min-cut; add a bounded secondary integer capacity
        # to choose the tight cut with the lowest value at the interior core.
        scale=1 if core is None else int(core.sum())+1
        c=cap.astype(np.int64)*scale
        if core is not None:c+=core
        if int(c.max())>=2**31-1 or int(c[self.u==self.s].sum())>=2**31-1:
            from flow import max_flow_min_cut
            _,side=max_flow_min_cut(self.V,self.net.edges,c,self.s,self.t)
            inside=np.zeros(self.V,dtype=bool);inside[list(side)]=True
        else:
            g=csr_matrix((c.astype(np.int32),self.v,self.ptr),shape=(self.V,self.V))
            rr=g-maximum_flow(g,self.s,self.t).flow
            rr.eliminate_zeros()
            inside=np.zeros(self.V,dtype=bool)
            inside[breadth_first_order(rr,self.s,directed=True,return_predecessors=False)]=True
        cross=inside[self.u]&~inside[self.v]
        return int(cap[cross].sum()),cross
    @lru_cache(maxsize=20)
    def information(self,p):
        cnt=(self.A[list(p)].sum(axis=0,dtype=np.int16) if p else np.zeros_like(self.w))
        cap=self.b+self.w*(cnt>0); flows=np.empty(self.n,dtype=int); cuts=[]
        for i in range(self.n):
            flows[i],cross=self.cut(cap[i]);cuts.append(cross)
        return cnt,cap,flows,cuts
    def obj(self,f):
        loss=np.maximum(0,self.net.target-f)
        return float(f.mean()-self.net.risk_aversion*np.sort(loss)[-self.tail:].mean())
    def row(self,i,counts,cap,cut,pareto):
        # min(1, sum x on owners) permits a tangent for each intersected arc.
        # At coverage count one, both supporting terms are tight at the proposal.
        fixed=(counts>0)
        if pareto:
            fixed=(counts>1)|((counts==1)&(self.mult[i]*self.B>=self.m))
            core=self.m*self.b[i]+self.w[i]*np.where(fixed,self.m,self.mult[i]*self.B)
            f,cross=self.cut(cap,core)
            if f!=int(cap[cut].sum()):raise ArithmeticError("secondary cut not tight")
            cut=cross
        term=self.w[i]*cut
        intercept=int((self.b[i]*cut).sum()+(term*fixed).sum())
        slope=self.A[:,i,:].astype(np.int32) @ (term*(~fixed)).astype(np.int32)
        return intercept,slope


class Guard(Conshdlr):
    def conscheck(self,constraints,solution,checkintegrality,checklprows,printreason,completely,**kw):
        a=self.owner
        p=a.policy(solution)
        if p is None:return {"result":SCIP_RESULT.INFEASIBLE}
        y=np.array([self.model.getSolVal(solution,v) for v in a.y])
        _,_,f,_=a.o.information(p)
        return {"result":SCIP_RESULT.INFEASIBLE if np.any(y>f+1e-7) else SCIP_RESULT.FEASIBLE}
    def consenfolp(self,constraints,nusefulconss,solinfeasible,**kw):
        a=self.owner;p=a.policy(None)
        if p is None:return {"result":SCIP_RESULT.FEASIBLE}  # SCIP's integrality handler branches.
        vals=np.array([self.model.getSolVal(None,v) for v in a.y])
        k=a.separate(p,vals)
        return {"result":SCIP_RESULT.CONSADDED if k else SCIP_RESULT.FEASIBLE}
    def consenfops(self,constraints,nusefulconss,solinfeasible,objinfeasible,**kw):
        return {"result":SCIP_RESULT.SOLVELP}
    def conslock(self,constraint,locktype,nlockspos,nlocksneg):
        for v in self.owner.x+self.owner.y:
            self.model.addVarLocksType(v,locktype,nlockspos+nlocksneg,nlockspos+nlocksneg)


class Engine:
    def __init__(self,net,mode,warm):
        self.o=o=Oracle(net);self.mode=mode;self.model=m=Model();m.hideOutput()
        m.setParam("parallel/maxnthreads",1);m.setParam("numerics/feastol",1e-9)
        m.setParam("limits/gap",0.);m.setParam("limits/absgap",0.)
        self.x=[m.addVar(vtype="B",name=f"x{j}") for j in range(o.m)]
        m.addCons(quicksum(self.x)==o.B)
        maxcaps=o.b+o.w
        fub=np.minimum(maxcaps[:,o.u==o.s].sum(axis=1),maxcaps[:,o.v==o.t].sum(axis=1))
        self.y=[m.addVar(ub=int(fub[i]),name=f"y{i}") for i in range(o.n)]
        eta=m.addVar(ub=net.target,name="eta")
        tail=[m.addVar(ub=net.target,name=f"z{i}") for i in range(o.n)]
        for i in range(o.n):m.addCons(tail[i]>=net.target-self.y[i]-eta)
        m.setObjective(quicksum(self.y)/o.n-net.risk_aversion*(eta+quicksum(tail)/o.tail),"maximize")
        self.added=0; self.keys=set();self.iterations=0
        if mode=="B10":
            # Fixed clusters using all pre-decision scenario capacities and
            # eligible increment weights. No scenario is dropped.
            feat=np.column_stack((o.b,o.w))
            feat=(feat-feat.mean(0))/np.maximum(1.,feat.std(0))
            self.groups=KMeans(n_clusters=max(1,min(o.n,math.ceil(math.sqrt(o.n)))),n_init=1,random_state=723).fit_predict(feat)
        if mode=="B9":
            m.setPresolve(SCIP_PARAMSETTING.OFF)
            m.setParam("misc/allowstrongdualreds",False);m.setParam("misc/allowweakdualreds",False)
            handler=Guard();handler.owner=self
            m.includeConshdlr(handler,"exactflow","scenario recourse feasibility",enfopriority=-10,chckpriority=-10,
                              sepafreq=-1,propfreq=-1,needscons=False)
            self.handler=handler
        cnt,cap,f,cuts=o.information(tuple(warm));self.best=o.obj(f);self.policy_best=tuple(warm)
        self.ub=o.obj(fub)
        for i in range(o.n):self.add([i],*o.row(i,cnt[i],cap[i],cuts[i],mode=="B8"))
        sol=m.createSol()
        for j,var in enumerate(self.x):m.setSolVal(sol,var,int(j in warm))
        loss=np.maximum(0,net.target-f);e=int(np.sort(loss)[-o.tail])
        m.setSolVal(sol,eta,e)
        for j in range(o.n):
            m.setSolVal(sol,self.y[j],int(f[j]));m.setSolVal(sol,tail[j],int(max(0,loss[j]-e)))
        m.addSol(sol)
    def add(self,indices,b,k):
        key=(tuple(indices),int(b),k.tobytes())
        if key in self.keys:return 0
        self.keys.add(key)
        self.model.addCons(quicksum(self.y[int(i)] for i in indices)<=b+quicksum(int(k[j])*self.x[j] for j in np.flatnonzero(k)))
        self.added+=1;return 1
    def policy(self,sol):
        xx=[self.model.getSolVal(sol,x) for x in self.x]
        if any(abs(v-round(v))>1e-6 for v in xx):return None
        p=tuple(i for i,v in enumerate(xx) if v>.5)
        return p if len(p)==self.o.B else None
    def separate(self,p,y):
        cnt,cap,f,cuts=self.o.information(p)
        obj=self.o.obj(f)
        if obj>self.best:self.best=obj;self.policy_best=p
        n=0; ids=np.flatnonzero(y>f+1e-7)
        if self.mode=="B10":
            # A cluster inequality is exact in its sum at the proposal.
            # If positive/negative residuals cancel within a group, separate
            # individual violated members to preserve the nonlinear risk term.
            for k in np.unique(self.groups[ids]):
                g=list(map(int,np.flatnonzero(self.groups==k)))
                if (y[g]-f[g]).sum()>1e-7:
                    rr=[self.o.row(i,cnt[i],cap[i],cuts[i],False) for i in g]
                    n+=self.add(g,sum(r[0] for r in rr),np.sum([r[1] for r in rr],axis=0))
            if n:return n
        for i in ids:
            i=int(i);n+=self.add([i],*self.o.row(i,cnt[i],cap[i],cuts[i],self.mode=="B8"))
        if len(ids) and n==0:raise ArithmeticError("violated existing cut")
        return n
    def run(self,start,limit):
        m=self.model
        while limit-(time.monotonic()-start)>.02:
            # SCIP time counters can be cumulative across freeTransform.
            m.setParam("limits/time",max(.01,limit-(time.monotonic()-start)))
            self.iterations+=1;m.optimize(); status=str(m.getStatus())
            self.ub=min(self.ub,float(m.getDualbound())+1e-8)
            sol=m.getBestSol()
            if sol is None:break
            p=self.policy(sol)
            if p is None:raise ArithmeticError("noninteger incumbent")
            y=np.array([m.getSolVal(sol,v) for v in self.y])
            _,_,f,_=self.o.information(p); obj=self.o.obj(f)
            if obj>self.best:self.best=obj;self.policy_best=p
            if self.ub+1e-6<self.best:raise ArithmeticError("bound below incumbent")
            if self.ub-self.best<=1e-6:break
            if self.mode=="B9":
                if status=="optimal" and np.any(y>f+1e-7):raise ArithmeticError("lazy recourse failure")
                break
            if status!="optimal":break
            m.freeTransform()
            if not self.separate(p,y):raise ArithmeticError("master gap with no violated cut")
        gap=max(0,self.ub-self.best)
        return dict(status="CERTIFIED" if gap<=1e-6 else "NOT_CERTIFIED",objective=self.best,upper_bound=max(self.best,self.ub),
                    gap_pct=100*gap/max(1e-9,abs(self.best)),policy=list(self.policy_best),cut_rows=self.added,
                    flow_calls=self.o.calls,master_solves=self.iterations)
