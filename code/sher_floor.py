import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
Xs=A[ST].values.astype(float); tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]; fit=tr[:int(len(tr)*.7)][::2]
T=A.iloc[te].reset_index(drop=True); excl=(T.label!='normal').values; wu=np.arange(3600); ex=excl.copy(); ex[wu]=True
evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
base=Consistency(grp,tgt,floor=1e-9).fit(Xs[fit])
R0=base.residuals(Xs[te]); E0=np.array([e for *_,e in base.M]); sdj=np.array([Xs[fit][:,j].std() for j,*_ in base.M])
for fl in [0.01,0.05,0.1,0.2,0.3]:
    e=np.maximum(E0,fl*sdj); R=R0*E0/e
    for k in [1,3]:
        s=np.sort(R,1)[:,-k:].mean(1); z=scale(s[wu],s)>1
        m,_=event_metrics(z,evs,ex,bev); print(f'floor {fl:4} k={k}: events {m["events_detected"]}/{m["n_events"]}  false-alarm seconds {m["false_alarm_seconds_frac"]:.3f}  benign ops alarmed {m["benign_ops_alarmed"]}/{m["n_benign_ops"]}')
print('median train residual std / target std:',np.round(np.median(E0/sdj),4), ' 90th pct:',np.round(np.percentile(E0/sdj,90),4))
