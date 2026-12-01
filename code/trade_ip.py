"""Exact integer formulations for the trade networks."""
import math,time
import numpy as np
from pyscipopt import Model,quicksum,SCIP_PARAMSETTING
from sklearn.cluster import KMeans
import solver_models as orig
class Trade:
    def info(self,p):
        raw=self.b+self.K[:,list(p)].sum(1);return np.minimum(1.,raw)
    def information(self,p):return None,None,self.info(p),None
    def policy(self,s):
        xx=[self.model.getSolVal(s,x) for x in self.x]
        if any(abs(v-round(v))>1e-6 for v in xx):return None
        p=tuple(i for i,v in enumerate(xx) if v>.5);return p if len(p)==3 else None
    def sep_single(self,i):
        if i in self.added:return 0
        self.model.addCons(self.y[i]<=self.b+quicksum(float(self.K[i,j])*self.x[j] for j in np.flatnonzero(self.K[i])))
        self.added.add(i);return 1
    def separate(self,p,theta):
        f=self.info(p); ids=np.flatnonzero(theta>f+1e-8)
        if self.mode=='B10' and len(ids):
            total=0
            for grp in sorted(set(self.groups[ids])):
                gi=np.flatnonzero(self.groups==grp);w=self.ct[gi]
                if w@(theta[gi]-f[gi])<1e-8:continue
                lin=f[gi]<1;J=gi[lin];weight=self.ct[J]
                key=(int(grp),tuple(int(i) for i in J))
                if key in self.groupcuts:continue
                coeff=weight@self.K[J];con=float(w[~lin].sum()+self.b*weight.sum())
                self.model.addCons(quicksum(int(self.ct[i])*self.y[i] for i in gi)<=con+quicksum(float(coeff[j])*self.x[j] for j in np.flatnonzero(coeff)))
                self.groupcuts.add(key);total+=1
            if total:return total
        return sum(self.sep_single(int(i)) for i in ids)
    def run(self,g,z,b,D,mode):
        self.mode=mode;self.b=b/D
        patterns,self.ct,rev=None,None,None
        patterns,self.ct=np.unique(z,axis=0,return_counts=True);self.K=patterns*g/D
        n,m=z.shape;k=(n+4)//5;t=len(self.ct);self.o=self
        model=self.model=Model();model.hideOutput();model.setParam('parallel/maxnthreads',1);model.setParam('numerics/feastol',1e-9)
        model.setParam('limits/gap',0.);model.setParam('limits/absgap',1e-10)
        self.x=[model.addVar(vtype='B') for i in range(m)];model.addCons(quicksum(self.x)==3)
        self.y=[model.addVar(lb=0.,ub=1.) for i in range(t)];eta=model.addVar(lb=0.,ub=1.)
        xi=[model.addVar(lb=0.,ub=1.) for i in range(t)]
        for i in range(t):model.addCons(xi[i]>=1-self.y[i]-eta)
        model.setObjective(quicksum(int(self.ct[i])*self.y[i]/n for i in range(t))-.15*(eta+quicksum(int(self.ct[i])*xi[i]/k for i in range(t))),'maximize')
        if mode=='B9':
            model.setPresolve(SCIP_PARAMSETTING.OFF);model.setParam('misc/allowstrongdualreds',False);model.setParam('misc/allowweakdualreds',False)
            self.handler=orig.Guard();self.handler.owner=self
            model.includeConshdlr(self.handler,'tradeflow','validate scenario service at integral portfolios',enfopriority=-10,chckpriority=-10,sepafreq=-1,propfreq=-1,needscons=False)
        if mode=='B10':
            feat=self.K.copy();feat=(feat-np.average(feat,weights=self.ct,axis=0))/np.maximum(1.,feat.std(0))
            self.groups=KMeans(n_clusters=min(t,math.ceil(math.sqrt(n))),n_init=1,random_state=723).fit_predict(feat,sample_weight=self.ct)
        self.added=set();self.groupcuts=set();warm=tuple(sorted(np.argsort(-(z.sum(0)*g),kind='stable')[:3]))
        raw=self.b+self.K[:,list(warm)].sum(1);core=self.b+(3/m)*self.K.sum(1)
        for i in range(t):
            if mode=='FULL' or raw[i]<1 or (mode=='B8' and raw[i]==1 and core[i]<1):self.sep_single(i)
        fw=self.info(warm);ls=np.repeat(1-fw,self.ct);ew=float(np.partition(ls,-k)[-k])
        sol=model.createSol()
        for j,x in enumerate(self.x):model.setSolVal(sol,x,int(j in warm))
        model.setSolVal(sol,eta,ew)
        for i in range(t):
            model.setSolVal(sol,self.y[i],float(fw[i]));model.setSolVal(sol,xi[i],max(0.,1-float(fw[i])-ew))
        model.addSol(sol);L=float(self.ct@fw/n-.15*np.partition(ls,-k)[-k:].mean());ub=1.;end=time.perf_counter()+30
        for it in range(1,101):
            model.setParam('limits/time',max(.01,end-time.perf_counter()));model.optimize();ub=min(ub,float(model.getDualbound()))
            sol=model.getBestSol()
            if sol is None:break
            p=self.policy(sol);assert p is not None
            f=self.info(p);loss=np.repeat(1-f,self.ct);L=max(L,float(self.ct@f/n-.15*np.partition(loss,-k)[-k:].mean()))
            if ub-L<=1e-7 or mode in ('FULL','B9') or time.perf_counter()>=end:break
            theta=np.array([model.getSolVal(sol,y) for y in self.y])
            if str(model.getStatus())!='optimal':break
            model.freeTransform()
            if self.separate(p,theta)==0:break
        res=dict(ok=ub-L<=1e-7,obj=L*D,ub=ub*D,it=it,rows=len(self.added)+len(self.groupcuts),solver=str(model.getStatus()))
        model.freeProb()
        if mode=='B9':self.handler.owner=None
        self.o=None;self.model=None
        return res
