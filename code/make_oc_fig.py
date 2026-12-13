"""Fig.: detections vs false episodes over a common alarm percentile; operator actions alarmed"""
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('code/make_figures.py').read().split('F=')[0])
R=pd.read_csv('work/sweep_oc.csv'); R=R[R.dataset.isin(['Data4Cyber','ProvICS','Sherlock'])]
D=[('Network view','Network','o'),('Process view (IF)','Physical (IF)','s'),('Score fusion','Score fusion (sum)','^'),('Consistency','Consistency','D'),('Ours','Ours: Network OR Consistency OR Command-response','p')]
def leg(ax,**kw): return ax.legend(handlelength=1.6,borderpad=0.4,labelspacing=0.3,**kw)
Q=sorted(R.q.unique()); CH=R[R.detector=='Network'].groupby('dataset').clean_hours.first().sum()
fig,axs=plt.subplots(1,2,figsize=(FULL,2.55),gridspec_kw=dict(wspace=0.28,width_ratios=[1.25,1]))
ax=axs[0]
for (lab,k,mk),c in zip(D,ML):
    g=R[R.detector==k].groupby('q')[['events_detected','false_episodes']].sum().loc[Q]
    x=np.maximum(g.false_episodes.values/CH*24,0.3); y=g.events_detected.values
    ax.plot(x,y,marker=mk,color=c,lw=1.3 if lab!='Ours' else 1.8,ms=4.5 if lab!='Ours' else 6,label=lab,mfc='white' if lab!='Ours' else c,mec=c)
ax.set_xscale('log'); ax.set_xlabel('False-alarm episodes per day'); ax.set_ylabel('Attacks detected (of 46)')
ax.set_ylim(10,46); ax.set_title('(a) Detection against false alarms')
leg(ax,loc='lower right',ncol=1)
ax=axs[1]; xs=np.arange(len(Q)); w=0.16
for i,((lab,k,mk),(col,h)) in enumerate(zip(D,HB)):
    v=[int(R[(R.detector==k)&(R.dataset=='Sherlock')&(R.q==q)].benign_ops_alarmed.iloc[0]) for q in Q]
    ax.bar(xs+(i-2)*w,v,w,color=col,hatch=h,edgecolor='black',lw=0.5,label=lab)
    for xx,vv in zip(xs+(i-2)*w,v):
        if vv==0: ax.text(xx,0.15,'0',ha='center',va='bottom',fontsize=6)
ax.set_xticks(xs); ax.set_xticklabels([f'{q:g}' for q in Q]); ax.set_xlabel('Alarm percentile of each detector or check')
ax.set_ylabel('Operator actions alarmed (of 10)'); ax.set_ylim(0,13.5); ax.set_title('(b) Legitimate operator actions (Sherlock)')
leg(ax,loc='upper center',ncol=3,fontsize=6.3,columnspacing=0.8)
fig.savefig('figs/fig_oc.pdf'); fig.savefig('figs/fig_oc.png',dpi=220)
import shutil; shutil.copy('figs/fig_oc.pdf','paper/figs/fig_oc.pdf'); shutil.copy('figs/fig_explain.pdf','paper/figs/fig_explain.pdf')
print(CH)
