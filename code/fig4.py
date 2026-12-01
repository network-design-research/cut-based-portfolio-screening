"""Plot the measured RSS traces for experiment 1. No interpolation or optimization.
Input: timestamped resident-memory measurements from both workloads.
"""
from pathlib import Path
import argparse,json,gzip,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix','axes.unicode_minus':False,'pdf.fonttype':42,'ps.fonttype':42,'font.size':9.0})
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--records',type=Path,default=HERE.parent/'data'/'profiling')
parser.add_argument('--out',type=Path,default=HERE.parent/"output")
args=parser.parse_args()
P=args.out
P.mkdir(parents=True,exist_ok=True)
styles=[
('CPS','CPS (Ours)', '#075787','-', 'D'),
('b1_partitioned_cvar','Partitioned CVaR','#4d746e',(0,(4,1.6)), 'X'),
('b2_minimax_regret','Minimax regret','#a95629',(0,(5,1.7)), 'o'),
('b3_wasserstein','Type-1 Wasserstein','#528243','-', 's'),
('b5_support_maximin','Support maximin','#5c5960',(0,(1,1.3)), '^'),
('b7_conditional_tv','Conditional total variation','#705b9b',(0,(4,1.5,1,1.5)), 'P'),
('b11_winf_one_flip','One-flip Wasserstein','#9a617e',(0,(2.4,1.3)), 'v'),
('b12_robust_satisficing','Robust satisficing','#327f86',(0,(6,1.6)), 'h')]
records=args.records
datasets={s:{} for s in ['BACI','Comtrade']}
for k,name,*_ in styles:
    root=records/'traces'/k
    bm=json.loads((root/'verified.json').read_bytes());bf=root/'samples.u64le.gz'
    assert hashlib.sha256(bf.read_bytes()).hexdigest()==bm['sha256']
    with gzip.open(bf,'rb') as f: raw=np.frombuffer(f.read(),dtype='<u8').reshape(-1,2)
    assert len(raw)==bm['samples_raw']
    ct=records/'Comtrade'; cm=json.loads((root/'comtrade.json').read_bytes()); arm=ct/('arm_'+k+'.json')
    assert cm['partners']==json.loads(arm.read_bytes())['partners'] and cm['verified_calls']==8
    for field,file in [('input_sha256',ct/'training.npz'),('original_record_sha256',arm)]:
        assert cm[field]==hashlib.sha256(file.read_bytes()).hexdigest()
    for dataset,xy in [('BACI',raw[raw[:,0]<=bm['worker_end_rel_ns']]),('Comtrade',np.asarray(cm['samples']))]:
        t=xy[:,0].astype(float)/1e9; y=(xy[:,1].astype(float)-float(xy[0,1]))/(2**20)
        assert len(t)>2 and np.all(np.diff(t)>0)
        datasets[dataset][k]=(t,y)
def panel(ax,dataset,letter,peak=False):
    if not peak:
        ax.set_title(letter+dataset+(': 200 products' if dataset=='BACI' else ': one aggregate market'),loc='left',pad=7,fontsize=11.4,fontweight='bold')
    ax.set_facecolor('white'); ax.spines[['right','top']].set_visible(False)
    for sp in ['bottom','left']:ax.spines[sp].set_color('#565656');ax.spines[sp].set_linewidth(.6)
    ax.grid(axis='y',color='#d9d9d9',lw=.4);ax.set_axisbelow(True)
    ax.tick_params(labelsize=9,width=.55,length=3,pad=2)
    # The first (linear) part includes t=0; no log-zero substitution.
    threshold=.01 if dataset=='BACI' else .001
    ax.set_xscale('symlog',linthresh=threshold,linscale=.72,base=10)
    axes_ticks=([0,.01,.1,1,10] if dataset=='BACI' else [0,.001,.01,.1,1])
    end=max(t[-1] for t,_ in datasets[dataset].values())
    ax.set_xlim(0,max(end*1.22,axes_ticks[-1]*1.04))
    ax.set_xticks(axes_ticks); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
    ax.minorticks_off();ax.set_ylim(-.34,7.25);ax.set_yticks([0,2,4,6])
    ax.tick_params(axis='x',bottom=True,labelbottom=True)
    ax.set_xlabel('Elapsed profiling time (s) ↓',fontsize=9.5,labelpad=4)
    ax.set_ylabel(('Peak increase so far' if peak else 'Current RSS increase')+' (MiB) ↓',fontsize=9.5,labelpad=3)
    for k,n,col,ls,mkr in styles[1:]+styles[:1]:
        t,y=datasets[dataset][k]
        if peak: y=np.maximum.accumulate(y)
        ours=k=='CPS'; lw=1.95 if ours else .72; zorder=14 if ours else 4
        ax.step(t,y,where='post',lw=lw,ls=ls,c=col,alpha=1 if ours else .87,zorder=zorder)
        ax.scatter(t[-1],y[-1],s=27 if ours else 17,marker=mkr,facecolor=col,edgecolor='white',lw=.35,zorder=zorder+1)
        if ours and peak:
            ax.annotate('CPS',xy=(t[-1],y[-1]),xytext=(5,4),textcoords='offset points',fontsize=8,color=col,weight='bold',va='bottom',zorder=22,bbox=dict(facecolor='white',edgecolor='none',pad=.4,alpha=.85))
def plot(ds,stem):
    single=len(ds)==1
    # Reserve vertical space for both rows of time labels.
    old_h=5.05; gap_extra=.35; new_h=old_h+gap_extra
    panel_h=old_h*(.917-.267)/(2+.15)
    fig,axs=plt.subplots(2,len(ds),figsize=(5.9 if single else 7.25,new_h),squeeze=False)
    fig.subplots_adjust(left=.105 if single else .07,right=.981,
                        bottom=.267*old_h/new_h,top=(.917*old_h+gap_extra)/new_h,
                        wspace=.23,hspace=.15+gap_extra/panel_h)
    for i,k in enumerate(ds):
        panel(axs[0,i],k,('' if single else ['(a)  ','(b)  '][i]))
        panel(axs[1,i],k,'',True)
    handles=[Line2D([],[],c=col,ls=ls,marker=mkr,mec='white',mew=.36,ms=5,lw=(1.9 if k=='CPS' else 1),label=n) for k,n,col,ls,mkr in styles]
    # Matplotlib fills legend columns from top to bottom.
    pos=[0,4,1,5,2,6,3,7];lg=fig.legend(handles=[handles[i] for i in pos],loc='lower center',bbox_to_anchor=(.5,.062*old_h/new_h),ncol=4,frameon=False,columnspacing=(.8 if single else 1.15),handlelength=1.8,handletextpad=.42,labelspacing=.5,fontsize=(8.1 if single else 9))
    lg.get_texts()[0].set_color(styles[0][2]);lg.get_texts()[0].set_weight('bold')
    from matplotlib.transforms import Bbox
    frame = 'tight' if single else Bbox.from_extents(13/72,21.6/72,515/72,350.6/72+gap_extra)
    fig.savefig(P/(stem+'.pdf'),bbox_inches=frame,pad_inches=.025,metadata={'Creator':'Python / Matplotlib','Title':'Portfolio selection memory profiles'})
    fig.savefig(P/(stem+'.png'),dpi=180,bbox_inches=frame,pad_inches=.025);plt.close(fig)
plot(['BACI','Comtrade'],'Fig4')
