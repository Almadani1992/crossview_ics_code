import pandas as pd, numpy as np, warnings, sys, time; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *; from identity import *
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
didx=[i for i,c in enumerate(ST) if c.split(':')[1] in ('closed','connected','target_active_power','target_reactive_power')]
Xs=A[ST].values.astype(float); tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
T=A.iloc[te].reset_index(drop=True); excl=(T.label!='normal').values; wu=np.arange(3600)
evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
c=pd.read_csv('work/sher_cmds_test.csv'); legit=np.zeros(len(T),bool); legit[(c[c.legit].sec-T.sec.min()).clip(0,len(T)-1).values]=True
Xt=Xs[te]
for tol in [1e-2,3e-2]:
  for init in ['warm-up','train+warm-up']:
    fitX=Xt[wu] if init=='warm-up' else np.r_[Xs[tr[::4]],Xt[wu]]
    t0=time.time(); s,blind,unc,segs=layout_identities(Xt,grp,tgt,didx,legit,fitX,W=300,rel_tol=tol)
    ex=excl|blind; ex[wu]=True
    thr=np.percentile(s[wu],99.5)       # threshold from the warm-up hour
    z=(s>max(thr,1.0))&~blind
    m,det=event_metrics(z,evs,ex,bev)
    print(f'tol {tol} init {init:13s}: thr {thr:.2f} events {m["events_detected"]}/{m["n_events"]}  false-alarm s {m["false_alarm_seconds_frac"]:.3f}  false ep/day {m["false_episodes_per_day"]:.1f}  benign ops {m["benign_ops_alarmed"]}/{m["n_benign_ops"]}  blind {blind.mean():.3f} uncommanded {int(unc.any())} ({time.time()-t0:.0f}s)')
    print('    identities per segment',[n for *_,n in segs],' hourly:',[round(float(z[i:i+3600][~ex[i:i+3600]].mean()),2) if (~ex[i:i+3600]).any() else None for i in range(0,len(z),3600)],' missed:',[n for n,v in det.items() if not v])
