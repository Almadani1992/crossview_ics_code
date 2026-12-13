import pandas as pd, numpy as np, ast, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({
    'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7,
    'axes.linewidth':0.8,'axes.edgecolor':'black','xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
    'xtick.major.size':3,'ytick.major.size':3,'axes.grid':False,'hatch.linewidth':0.5,'hatch.color':'black',
    'legend.frameon':True,'legend.fancybox':False,'legend.edgecolor':'black','legend.framealpha':1.0,
    'pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':0.02,'lines.linewidth':1.3,'lines.markersize':4.5})
FULL,COL=7.16,3.45
HB=[('#2E9AFE','xxx'),('#F21D1D','///'),('#B04DF5','---'),('#FFFF33','\\\\\\'),('#4CC93A','xx'),('#FF9F1C','...')]
ML=['#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F']
F='figs/'; W='work/'
R=pd.read_csv(W+'final_eval_v2.csv'); R=R[R.dataset!='ProvICS (post-sabotage period excluded)']
OURS='Ours: Network OR Consistency OR Command-response'
DET=['Network','Physical (IF)','Score fusion (sum)','Consistency','Command-response (freeze)',OURS]
LAB={'Network':'Network','Physical (IF)':'Physical','Score fusion (sum)':'Score fusion','Consistency':'Consistency',
     'Command-response (freeze)':'Command-response',OURS:'Ours'}
DS=['Data4Cyber','ProvICS','Sherlock']
def save(fig,n): fig.savefig(F+n+'.pdf'); fig.savefig(F+n+'.png',dpi=220); plt.close(fig)
def leg(ax,**kw): return ax.legend(handlelength=1.6,borderpad=0.4,labelspacing=0.3,**kw)

# ---------------- Fig. 2: which view sees which attack (event x detector)
EV={}
import final_lib
for d in DS:
    r=R[R.dataset==d]; allev=set()
    for x in r.itertuples(): allev|=set(ast.literal_eval(x.detected))
    EV[d]=r
names={}
def short(d,e):
    if d=='Data4Cyber':
        sc,ph=e.split(':'); ph=ph.replace('industroyer_active_solar_power','command misuse (PV)').replace('industroyer_active_battery_storage','command misuse (BSS)')
        ph=ph.replace('mitm_phase_','MITM FDI ').replace('attack_mqtt','MQTT compromise').replace('mqtt_price_manipulation','price manipulation'); return f'{sc} {ph}'
    if d=='ProvICS':
        c,p=e.split(':'); return f'{c} {p.replace("_"," ")}'
    i,k=e.split(':'); return f'#{i} {k}'
# event lists (all evaluated events) from a fresh evaluation run's metadata
import pickle
fig,axs=plt.subplots(1,3,figsize=(FULL,4.6),gridspec_kw=dict(width_ratios=[1,1,1],wspace=1.15))
allev=pickle.load(open(W+'event_lists.pkl','rb'))
for ax,d in zip(axs,DS):
    ev=allev[d]; r=R[R.dataset==d].set_index('detector')
    M=np.array([[e in set(ast.literal_eval(r.loc[k,'detected'])) for k in DET] for e in ev],float)
    ax.imshow(np.zeros_like(M),cmap='Greys',vmin=0,vmax=1,aspect='auto')
    ax.axvspan(len(DET)-1.5,len(DET)-0.5,color='0.88',lw=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i,j]: ax.plot(j,i,'s',ms=4.2,color='black')
    ax.set_xticks(range(len(DET))); ax.set_xticklabels([LAB[k] for k in DET],rotation=60,ha='right')
    ax.set_yticks(range(len(ev))); ax.set_yticklabels([short(d,e) for e in ev],fontsize=6)
    ax.set_xticks(np.arange(-.5,len(DET)),minor=True); ax.set_yticks(np.arange(-.5,len(ev)),minor=True)
    ax.grid(which='minor',color='0.75',lw=0.4); ax.tick_params(which='minor',length=0); ax.tick_params(top=False,right=False)
    ax.set_title(f'({"abc"[DS.index(d)]}) {d}',fontsize=8.5)
save(fig,'fig_detect_map')

# ---------------- Fig. 3: detection and false alarms per dataset
D5=['Network','Physical (IF)','Score fusion (sum)','Consistency',OURS]
fig,(a,b)=plt.subplots(1,2,figsize=(FULL,2.3))
x=np.arange(3); w=0.16
for k,dname in enumerate(D5):
    det=[100*R[(R.dataset==d)&(R.detector==dname)].events_detected.iloc[0]/R[(R.dataset==d)&(R.detector==dname)].n_events.iloc[0] for d in DS]
    fa=[R[(R.dataset==d)&(R.detector==dname)].false_episodes_per_day.iloc[0] for d in DS]
    c,h=HB[k]
    a.bar(x+(k-2)*w,det,w,color=c,hatch=h,edgecolor='black',lw=0.6,label=LAB[dname])
    b.bar(x+(k-2)*w,np.maximum(fa,0.3),w,color=c,hatch=h,edgecolor='black',lw=0.6,label=LAB[dname])
for ax in (a,b): ax.set_xticks(x); ax.set_xticklabels(DS)
a.set_ylabel('Attacks detected (%)'); a.set_ylim(0,110); a.set_title('(a) Detection',fontsize=8.5)
b.set_yscale('log'); b.set_ylim(0.2,600); b.set_ylabel('False-alarm episodes per day'); b.set_title('(b) False alarms',fontsize=8.5)
b.axhline(0.3,color='black',lw=0.4,ls=':'); b.text(-0.45,0.34,'0',fontsize=6.5,ha='left')
leg(a,loc='upper center',ncol=5,bbox_to_anchor=(1.1,1.33))
save(fig,'fig_det_fa')

# ---------------- Fig. 4: timelines (ProvICS consistency, Sherlock command-aware network + freeze)
Z=pd.read_pickle(W+'final_scores_v2.pkl'); meta=pickle.load(open(W+'timeline_meta.pkl','rb'))
fig,(a,b)=plt.subplots(2,1,figsize=(FULL,3.6),gridspec_kw=dict(hspace=0.55))
z=Z['Z2']['Consistency']; t=np.arange(len(z))/3600
for (c,s,e) in meta['prov_campaigns']: a.axvspan(s/3600,e/3600,color='0.82',lw=0)
a.plot(t,np.clip(z,1e-2,None),color=ML[0],lw=0.6,label='Consistency score')
a.plot(t,np.clip(Z['Z2']['Network'],1e-2,None),color=ML[1],lw=0.5,alpha=0.8,label='Network score')
a.axhline(1,color='black',ls='--',lw=0.8,label='Alarm threshold'); a.set_yscale('log'); a.set_ylim(1e-2,1e5)
for (c,s,e) in meta['prov_campaigns']: a.text((s+e)/7200,2e4,c,ha='center',fontsize=7)
a.axvspan(meta['prov_dmg'][0]/3600,meta['prov_dmg'][1]/3600,facecolor='none',edgecolor='black',hatch='///',lw=0.0)
a.text(np.mean(meta['prov_dmg'])/3600,2e2,'plant still abnormal\n(labelled normal)',ha='center',fontsize=6.5,bbox=dict(fc='white',ec='none',pad=0.5))
a.set_xlim(0,t[-1]); a.set_ylabel('Score / threshold'); a.set_xlabel('Time in attack recording (h)'); a.set_title('(a) ProvICS',fontsize=8.5)
leg(a,loc='upper left',ncol=3,fontsize=6.5)
t=np.arange(len(Z['Z3']['Network (command-aware)']))/3600
for (n,s,e) in meta['sher_attacks']: b.axvspan(s/3600,e/3600,color='0.82',lw=0)
for (n,s,e) in meta['sher_benign']: b.axvline(s/3600,color=ML[4],lw=1.0,ls=':')
b.plot(t,np.clip(Z['Z3']['Network (command-aware)'],1e-2,None),color=ML[1],lw=0.5,label='Network (command-aware)')
fr=Z['Z3']['Command-response (freeze)']>0
b.plot(t[fr],np.full(fr.sum(),3e3),'|',color=ML[3],ms=6,label='Unexplained freeze')
b.axhline(1,color='black',ls='--',lw=0.8); b.set_yscale('log'); b.set_ylim(1e-2,1e5); b.set_xlim(0,t[-1])
b.plot([],[],color=ML[4],ls=':',label='Legitimate operator action')
b.set_ylabel('Score / threshold'); b.set_xlabel('Time in test recording (h)'); b.set_title('(b) Sherlock',fontsize=8.5)
leg(b,loc='upper left',ncol=3,fontsize=6.5)
save(fig,'fig_timeline')

# ---------------- Fig. 5: robustness to clock offset and threshold
S=pd.read_csv(W+'sweep_shift.csv'); S=S[S.dataset!='ProvICS (post-sabotage period excluded)']
fig,axs=plt.subplots(1,3,figsize=(FULL,2.1),gridspec_kw=dict(wspace=0.35))
for ax,d in zip(axs,DS):
    for k,(dn,m) in enumerate([(OURS,'o'),('Score fusion (sum)','s'),('Network','^')]):
        r=S[(S.dataset==d)&(S.detector==dn)].sort_values('shift')
        OFF=[-30,-10,-5,-2,0,2,5,10,30]; pos={v:i for i,v in enumerate(OFF)}
        ax.plot([pos[v] for v in r['shift']],100*r.events_detected/r.n_events,marker=m,color=ML[k],label=LAB[dn],mfc='white' if k else ML[k])
    ax.set_xticks(range(9)); ax.set_xticklabels(['−30','−10','−5','−2','0','2','5','10','30'],fontsize=7)
    ax.set_ylim(0,105); ax.set_xlabel('Network clock offset (s)'); ax.set_title(f'({"abc"[DS.index(d)]}) {d}',fontsize=8.5)
axs[0].set_ylabel('Attacks detected (%)'); leg(axs[0],loc='lower left')
save(fig,'fig_offset')
print('figures written')
