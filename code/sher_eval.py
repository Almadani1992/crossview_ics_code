import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
NET=[c for c in A.columns if c.startswith('net.') and 'ip_new_ipmac' not in c]
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]
ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]
grp=[c.split(':')[0] for c in ST]
Xn=np.log1p(A.groupby('recording')[NET].transform(lambda s:s.rolling(5,min_periods=1).sum()).values)
Xs=A[ST].values.astype(float)
tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
fit=tr[:int(len(tr)*.7)][::2]; cal=tr[int(len(tr)*.7):]
T=A.iloc[te].reset_index(drop=True)
dets={'Network':(Xn,MaxZ()),'Process (IF)':(Xs,IF()),'Consistency':(Xs,Consistency(grp,tgt))}
S={};Sc={}
for k,(X,m) in dets.items():
    m.fit(X[fit]); S[k]=m.score(X[te]); Sc[k]=m.score(X[cal])
# events
evs=[];bev=[]
for ev,g in T[T.event!=''].groupby('event'):
    a,b=g.index.min(),g.index.max()
    if (g.label=='benign_op').all(): bev.append((ev,a,b))
    else: evs.append((ev,a,b))
excl=(T.label!='normal').values
# protocol A: threshold from held-out training data;  protocol B: threshold from first hour of the monitored recording
wu=np.arange(3600)
res=[]
for proto in ['A: calibrate on training recording','B: calibrate on first hour of monitored recording']:
    Z={}
    for k in S:
        c=Sc[k] if proto.startswith('A') else S[k][wu]; Z[k]=scale(c,S[k])
    cf=(Sc['Network'] if proto.startswith('A') else S['Network'][wu]); cp=(Sc['Process (IF)'] if proto.startswith('A') else S['Process (IF)'][wu])
    # sum-z fusion of scaled scores, re-thresholded
    zc_n=scale(cf,cf); zc_p=scale(cp,cp); Z['Score fusion (sum)']=scale(zc_n+zc_p,Z['Network']+Z['Process (IF)'])
    Z['Ours: Network OR Consistency']=np.maximum(Z['Network'],Z['Consistency'])
    ex=excl.copy()
    if proto.startswith('B'): ex[wu]=True
    for k,z in Z.items():
        m,det=event_metrics(z>1,evs,ex,bev); m.update(protocol=proto[:1],detector=k); res.append(m)
        if proto.startswith('B'): print(k, {n.split(':')[1][:6]+n.split(':')[0]:int(v) for n,v in det.items()})
R=pd.DataFrame(res); pd.set_option('display.width',250)
print(R[['protocol','detector','events_detected','n_events','median_delay_s','false_episodes_per_day','false_alarm_seconds_frac','benign_ops_alarmed','n_benign_ops']].round(3).to_string(index=False))
R.to_csv('work/sher_eval_v1.csv',index=False)
import pickle; pickle.dump(dict(S=S,Sc=Sc,evs=evs,bev=bev,excl=excl),open('work/sher_scores_v1.pkl','wb'))
z=scale(S['Consistency'][wu],S['Consistency'])>1
print('consistency alarm fraction per hour (normal seconds only):',[round(z[i:i+3600][~excl[i:i+3600]].mean(),2) for i in range(0,len(z),3600)])
# which variables dominate the residuals in hour 6?
m=dets['Consistency'][1]; Rr=m.residuals(Xs[te][5*3600:6*3600]); names=[ST[j] for j,*_ in m.M]
top=pd.Series(np.median(Rr,0),index=names).sort_values(ascending=False).head(12); print(top.round(1))
sw=[c for c in ST if c.endswith(':closed') or c.endswith(':connected')]
ch=(T[sw].diff().abs().sum(1)>0); print('seconds with switch/connection state changes in test:',int(ch.sum()), 'first at', int(np.argmax(ch.values)))
