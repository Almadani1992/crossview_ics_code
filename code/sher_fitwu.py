import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
Xs=A[ST].values.astype(float); tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
T=A.iloc[te].reset_index(drop=True); excl=(T.label!='normal').values; wu=np.arange(3600); ex=excl.copy(); ex[wu]=True
evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
for name,fit in [('train only',tr[::2]),('warm-up only',te[wu]),('train + warm-up',np.r_[tr[::4],te[wu]])]:
    con=Consistency(grp,tgt).fit(Xs[fit]); R=con.residuals(Xs[te])
    for k in [1,3]:
        s=np.sort(R,1)[:,-k:].mean(1); z=scale(s[wu[1800:]],s)>1    # threshold from 2nd half of warm-up (not used... see note)
        m,det=event_metrics(z,evs,ex,bev)
        print(f'{name:16s} k={k}: targets {len(con.M)}  events {m["events_detected"]}/{m["n_events"]}  false-alarm s {m["false_alarm_seconds_frac"]:.3f}  false ep/day {m["false_episodes_per_day"]:.1f}  benign ops {m["benign_ops_alarmed"]}/{m["n_benign_ops"]}')
        print('   hourly false-alarm frac:',[round(z[i:i+3600][~ex[i:i+3600]].mean(),2) if (~ex[i:i+3600]).any() else None for i in range(0,len(z),3600)])
