"""Draw Fig5 from the verified 17-level CPS summaries; no re-simulation."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
ROOT=Path(__file__).resolve().parents[1]/'output'

def main():
    summary=json.loads((ROOT.parent/'data/stress/grid_summary.json').read_bytes())
    x=np.array([r['availability_pct'] for r in summary]); assert list(x)==list(range(10,91,5))
    mu=np.array([[r['independent'],r['common_shock']] for r in summary])
    lo,hi=np.array([[r['independent_ci'],r['common_shock_ci']] for r in summary]).transpose(2,0,1)
    diff=np.array([r['paired_loss'] for r in summary]); dl,dh=np.array([r['loss_ci'] for r in summary]).T
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42,
        'ps.fonttype':42,'axes.linewidth':.65,'axes.labelpad':5,'axes.edgecolor':'#555555','xtick.color':'#303030',
        'ytick.color':'#303030','text.color':'#202020','axes.labelcolor':'#202020','savefig.facecolor':'white'})
    navy,rust,ink='#215778','#A54D2C','#3D4145'
    fig,(a,b)=plt.subplots(2,1,figsize=(6.35,5.0),gridspec_kw={'height_ratios':[1.12,1]})
    fig.subplots_adjust(left=.112,right=.975,top=.922,bottom=.112,hspace=.79)
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False)
        ax.tick_params(width=.6,length=3,labelsize=9.4)
        ax.set_xlim(7,93);ax.set_xticks(x, [f'{v}%' for v in x])
        ax.set_xlabel('Mean first-leg availability')
        ax.tick_params(axis='x',labelsize=8.5)
        ax.set_axisbelow(True);ax.grid(axis='y',lw=.42,color='#dedede')
    def panel(ax,label):
        ax.text(0,1.075,label,transform=ax.transAxes,weight='bold',fontsize=11.1,va='bottom')
    panel(a,'(a)  Service under independent and shared outages')
    for j,color in enumerate((navy,rust)): a.fill_between(x,lo[:,j],hi[:,j],lw=0,color=color,alpha=.12)
    a.plot(x,mu[:,0],color=navy,lw=1.5,marker='o',ms=4.6,mfc='white',mew=1.15,label='Independent outages')
    a.plot(x,mu[:,1],color=rust,lw=1.25,ls=(0,(4,3)),marker='x',ms=3.6,mew=1.05,label='Common shocks')
    a.set_ylabel(r'Risk-adjusted score $\uparrow$');a.yaxis.set_major_locator(MultipleLocator(5))
    a.set_ylim(5*math.floor((lo.min()-.5)/5),5*math.ceil((hi.max()+.5)/5))
    a.legend(loc='upper left',frameon=False,fontsize=9.2,borderaxespad=.35,handlelength=2.3,labelspacing=.25)
    panel(b,'(b)  Additional loss from common shocks')
    b.axhline(0,color='#747474',lw=.7,ls=(0,(3,3)),zorder=1)
    b.fill_between(x,dl,dh,lw=0,color=ink,alpha=.16,zorder=2)
    b.plot(x,diff,marker='o',ms=3.8,lw=1.45,color=ink,zorder=3)
    b.set_ylabel(r'Score loss (points) $\downarrow$')
    b.set_ylim(min(0.,dl.min())-.017,dh.max()+.070);b.yaxis.set_major_locator(MultipleLocator(.1))
    for j in sorted({0,int(diff.argmax()),len(x)-1}):
        b.annotate(f'{diff[j]:.3f}',(x[j],dh[j]),xytext=(0,4),textcoords='offset points',
                   ha='center',va='bottom',fontsize=9.4)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in (a,b):
        ticks=[t.get_window_extent(renderer) for t in ax.get_xticklabels()]
        assert len(ticks)==17 and all(u.x1+2 < v.x0 for u,v in zip(ticks,ticks[1:])), 'Overlapping tick labels'
    assert a.xaxis.label.get_window_extent(renderer).y0 > b.texts[0].get_window_extent(renderer).y1 + 3
    fig.savefig(ROOT/'Fig5.pdf',metadata={'Title':'Frozen CPS portfolios under outages: 10% to 90% mean availability',
        'Subject':'BACI main cohort; pointwise 95% product-bootstrap intervals'})
    fig.savefig(ROOT/'Fig5.png',dpi=250)
    plt.close(fig)
    for r in summary:
        print('{availability_pct:2} {independent:9.5f} {common_shock:9.5f} {paired_loss:8.5f}'.format(**r),r['loss_ci'])
if __name__=='__main__':main()
