"""Fig.: residual map of the cross-device consistency check on Data4Cyber S4 and S5 (explained alarms)"""
import sys; sys.path.insert(0,'code')
import pandas as pd, numpy as np, warnings, matplotlib; warnings.filterwarnings('ignore'); matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import Consistency
exec(open('code/make_figures.py').read().split('F=')[0])   # shared MATLAB-style rcParams
A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype) not in ('str','object','string')]
Xp=A[PHY].values.astype(float); grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
s0=np.where(A.scenario=='S0')[0]; fit=s0[:int(len(s0)*.7)]
C=Consistency(grp,tgt).fit(Xp[fit]); names=[PHY[j] for j,*_ in C.M]
DEV={'Substation-AC-Meter':'Substation','PV-Inverter-AC-Meter':'PV inverter','BSS-Inverter-AC-Meter':'BSS inverter','Load-A-AC-Meter':'Load A','Load-B-AC-Meter':'Load B',
     'Battery-SOC-Reported':'SOC reported','Battery-SOC-Reference':'SOC reference','MQTT-Price-Signal':'Price signal'}
QN={'p_sum3':'$P$','q_sum3':'$Q$','i_sum3':'$I$','soc_value':'','price_eur_per_kwh':''}
lab=[(DEV[n.split('.')[0]]+' '+QN[n.split('.')[1]]).strip() for n in names]
order=np.argsort([list(DEV).index(n.split('.')[0])*10+list(QN).index(n.split('.')[1]) for n in names])
fig,axs=plt.subplots(1,2,figsize=(FULL,2.75),sharey=True,gridspec_kw=dict(wspace=0.06))
for ax,sc,tt in zip(axs,['S4','S5'],['(a) Data4Cyber S4: MITM on loads and PV','(b) Data4Cyber S5: MITM on loads, PV and BSS']):
    idx=np.where(A.scenario==sc)[0]; g=A.iloc[idx].reset_index(drop=True)
    R=np.log10(np.maximum(C.residuals(Xp[idx])[:,order],1e-2))
    im=ax.imshow(R.T,aspect='auto',cmap='viridis',vmin=-0.5,vmax=2.5,interpolation='nearest',extent=[0,len(idx)/60,len(order)-0.5,-0.5])
    ph=g.attack_phase.astype(str).values; ch=[0]+[i for i in range(1,len(ph)) if ph[i]!=ph[i-1]]+[len(ph)]
    segs=list(zip(ch[:-1],ch[1:])); longest={}
    for a,b in segs:
        p=ph[a]
        if b-a>longest.get(p,(0,0))[1]-longest.get(p,(0,0))[0]: longest[p]=(a,b)
    for a,b in segs:
        p=ph[a]
        if 'phase_1' in p or 'phase_2' in p:
            ax.axvline(a/60,color='white',lw=1.0,ls='--')
            if longest[p]==(a,b): ax.text((a+b)/120,-0.9,'MITM '+p[-1],ha='center',va='bottom',fontsize=7)
        elif 'recon' in p: ax.axvline(a/60,color='white',lw=0.8,ls=':')
        else: ax.axvline(a/60,color='white',lw=1.0,ls='--') if a>0 else None
    ax.set_title(tt,pad=11); ax.set_xlabel('Time in run (min)')
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([lab[k] for k in order],fontsize=6.5)
cb=fig.colorbar(im,ax=axs,pad=0.012,fraction=0.025); cb.set_label(r'$\log_{10}\,r_j(t)$'); cb.ax.tick_params(direction='in')
fig.savefig('figs/fig_explain.pdf'); fig.savefig('figs/fig_explain.png',dpi=220)
import shutil; shutil.copy('figs/fig_explain.pdf','paper/figs/fig_explain.pdf')
