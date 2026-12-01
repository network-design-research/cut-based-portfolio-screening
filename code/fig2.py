"""Construct the screening illustration from the two-slot instance in the text."""
from itertools import combinations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],
    "mathtext.fontset":"stix","pdf.fonttype":42,"axes.spines.right":False,
    "axes.spines.top":False,"font.size":10})
cap=np.array([6,5,4,2,1]);z=np.array([[1,1,1,0,1],[0,1,1,1,0],[1,0,1,1,0],[1,1,0,0,1]])
choices=list(combinations(range(5),2)); warm=(0,1)
def raw(x):return 1+(z[:,x]*cap[list(x)]).sum(axis=1)
def obj(x):
    f=np.minimum(10,raw(x));return f.mean()-.25*(10-min(f))
tail=np.argmin(np.minimum(10,raw(warm)));weights=np.full(4,.25);weights[tail]+=.25
def support(x):return weights@np.where(raw(warm)<=10,raw(x),10)-2.5
L=obj(warm);rows=sorted(choices,key=lambda x:(-support(x),x))
assert all(obj(x)<=support(x) for x in rows) and sum(support(x)<L for x in rows)==5
fig,ax=plt.subplots(figsize=(5.6,2.72));yy=np.arange(10)[::-1]
for y,x in zip(yy,rows):
    a,b=obj(x),support(x);ax.plot([a,b],[y,y],lw=1.0,color="#828282",zorder=1)
ax.scatter([obj(x) for x in rows],yy,s=19,c="#303030",label="Exact objective",zorder=3)
ax.scatter([support(x) for x in rows],yy,s=36,facecolors="none",edgecolors="#215677",linewidths=1.2,label="Screening upper bound",zorder=4)
ax.axvline(L,color="#80543d",ls=(0,(4,3)),lw=1,label="Incumbent (7.25)",zorder=0)
ax.set(yticks=yy,yticklabels=["".join("ABCDE"[j] for j in x) for x in rows],xlabel="Risk-adjusted throughput",ylabel="Action pair",ylim=(-.6,9.7),xlim=(0,9.25),xticks=range(0,10))
ax.tick_params(axis="y",length=0);ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,fontsize=8,handletextpad=.35,columnspacing=1.1)
fig.subplots_adjust(left=.14,right=.98,bottom=.20,top=.83)
fig.savefig((Path(__file__).resolve().parents[1]/'output')/'Fig2.pdf',bbox_inches="tight",pad_inches=.025)
