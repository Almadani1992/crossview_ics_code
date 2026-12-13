import pandas as pd, numpy as np, warnings, sys, pickle; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
NET=[c for c in A.columns if c.startswith('net.') and 'ip_new_ipmac' not in c]
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]
ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
DISC=[c for c in ST if c.split(':')[1] in ('closed','connected','target_active_power','target_reactive_power','explicit_control')]
Xn=np.log1p(A.groupby('recording')[NET].transform(lambda s:s.rolling(5,min_periods=1).sum()).values)
Xs=A[ST].values.astype(float)
tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
fit=tr[:int(len(tr)*.7)][::2]; cal=tr[int(len(tr)*.7):]
T=A.iloc[te].reset_index(drop=True)
net=MaxZ().fit(Xn[fit]); proc=IF().fit(Xs[fit]); con=Consistency(grp,tgt).fit(Xs[fit])
Sn,Sp=net.score(Xn[te]),proc.score(Xs[te]); Scn,Scp=net.score(Xn[cal]),proc.score(Xs[cal])
Rte=con.residuals(Xs[te],signed=True); Rcal=con.residuals(Xs[cal],signed=True)
disc=(T[DISC].diff().abs().sum(1)>0).values
cmd=(T['net.n302.asdu_command']>0).values
Tc=A.iloc[cal].reset_index(drop=True); disc_c=(Tc[DISC].diff().abs().sum(1)>0).values; cmd_c=(Tc['net.n302.asdu_command']>0).values
evs=[];bev=[]
for ev,g in T[T.event!=''].groupby('event'):
    a,b=g.index.min(),g.index.max()
    (bev if (g.label=='benign_op').all() else evs).append((ev,a,b))
excl=(T.label!='normal').values
wu=np.arange(3600)
print('test: discrete changes',int(disc.sum()),' commanded:',int((disc&np.convolve(cmd,np.ones(18),'same').astype(bool)).sum()))
res=[]
for proto in ['A','B']:
    if proto=='A':
        sa,ma,ua=anchored_consistency(Rte,disc,cmd,np.arange(0)) if False else (None,None,None)
        # anchor & threshold from training calibration data
        s_c,_,_=anchored_consistency(Rcal,disc_c,cmd_c,np.arange(len(cal)))
        anc=np.median(Rcal,0)
        s_t,mask,unc=anchored_consistency(np.vstack([Rcal,Rte]),np.r_[disc_c,disc],np.r_[cmd_c,cmd],np.arange(len(cal)))
        s_t,mask,unc=s_t[len(cal):],mask[len(cal):],unc[len(cal):]
        cN,cP,cC,cCp=Scn,Scp,s_c,np.sort(np.abs(Rcal),1)[:,-3:].mean(1)
    else:
        s_t,mask,unc=anchored_consistency(Rte,disc,cmd,wu)
        cN,cP,cC,cCp=Sn[wu],Sp[wu],s_t[wu],np.sort(np.abs(Rte[wu]),1)[:,-3:].mean(1)
    plain=np.sort(np.abs(Rte),1)[:,-3:].mean(1)
    Z={'Network':scale(cN,Sn),'Process (IF)':scale(cP,Sp),'Consistency (plain)':scale(cCp,plain)}
    Z['Score fusion (sum)']=scale(scale(cN,cN)+scale(cP,cP),Z['Network']+Z['Process (IF)'])
    zc=scale(cC,s_t); zc[mask]=0
    Z['Consistency (command-anchored)']=zc
    Z['Uncommanded change flag']=unc*2.0
    Z['Ours: Network OR anchored Consistency OR uncommanded']=np.maximum.reduce([Z['Network'],zc,unc*2.0])
    ex=excl.copy()
    if proto=='B': ex[wu]=True
    for k,z in Z.items():
        m,det=event_metrics(z>1,evs,ex,bev); m.update(protocol=proto,detector=k); res.append(m)
        if proto=='B' and k.startswith('Ours'): print('missed:',[n for n,v in det.items() if not v])
R=pd.DataFrame(res); pd.set_option('display.width',250)
print(R[['protocol','detector','events_detected','n_events','median_delay_s','false_alarm_seconds_frac','false_episodes_per_day','benign_ops_alarmed','n_benign_ops']].round(3).to_string(index=False))
R.to_csv('work/sher_eval_v2.csv',index=False)
z=Z['Consistency (command-anchored)']>1
print('anchored consistency alarm fraction per hour (B, normal s):',[round(z[i:i+3600][~excl[i:i+3600]].mean(),2) for i in range(0,len(z),3600)])
