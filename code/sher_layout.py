import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
didx=[i for i,c in enumerate(ST) if c.split(':')[1] in ('closed','connected','target_active_power','target_reactive_power')]
Xs=A[ST].values.astype(float); tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
T=A.iloc[te].reset_index(drop=True); excl=(T.label!='normal').values
evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
c=pd.read_csv('work/sher_cmds_test.csv'); legit=np.zeros(len(T),bool); legit[(c[c.legit].sec-T.sec.min()).clip(0,len(T)-1).values]=True
for W in [int(x) for x in sys.argv[1:]] or [600]:
    for lib_from_train in [True,False]:
        m=LayoutAwareConsistency(grp,tgt,didx,W=W)
        if lib_from_train: m.fit_library(Xs[tr])
        else: m.lib={}
        s,blind,unc=m.run(Xs[te],legit)
        thr=1.0     # residuals already scaled by their held-out 99.5th percentile
        z=(s>thr)&~blind
        ex=excl|blind
        mm,det=event_metrics(z,evs,ex,bev)
        print(f'W={W} library_from_train={lib_from_train}: events {mm["events_detected"]}/{mm["n_events"]} delay {mm["median_delay_s"]}  false-alarm s {mm["false_alarm_seconds_frac"]:.3f}  false ep/day {mm["false_episodes_per_day"]:.1f}  benign ops alarmed {mm["benign_ops_alarmed"]}/{mm["n_benign_ops"]}  blind {blind.mean():.3f}  uncommanded {int(unc.any())}')
        print('   missed:',[n for n,v in det.items() if not v],' segments:',[(a,src) for a,b,src in m.segments])
        print('   hourly false-alarm frac:',[round(z[i:i+3600][~ex[i:i+3600]].mean(),3) if (~ex[i:i+3600]).any() else None for i in range(0,len(z),3600)])
