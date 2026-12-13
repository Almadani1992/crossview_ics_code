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
con=Consistency(grp,tgt).fit(Xs[fit]); Rs=con.residuals(Xs[te],signed=True)
np.save('work/sher_Rs.npy',Rs)
for H in [300,900,1800,3600]:
    # threshold: 99.5th pct of the un-frozen score on the warm-up hour (scaled), then rerun with freezing
    s0=adaptive_consistency(Rs,wu,H); lo,hi=np.median(s0[wu]),np.percentile(s0[wu],99.5)
    s=adaptive_consistency(Rs,wu,H,thr=hi); z=(s-lo)/(hi-lo)>1
    m,det=event_metrics(z,evs,ex,bev)
    print(f'half-life {H:5d}s: events {m["events_detected"]}/{m["n_events"]}  delay {m["median_delay_s"]}  false-alarm s {m["false_alarm_seconds_frac"]:.3f}  false episodes/day {m["false_episodes_per_day"]:.1f}  benign ops {m["benign_ops_alarmed"]}/{m["n_benign_ops"]}  missed {[n for n,v in det.items() if not v]}')
