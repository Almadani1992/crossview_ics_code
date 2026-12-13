import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *; from explain import CommandResponse
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
M=[c for c in ST if c.split(':')[1] in MEAS]
tr=A[A.recording=='train'].reset_index(drop=True); T=A[A.recording=='test'].reset_index(drop=True)
ctr=pd.read_csv('work/sher_cmds_train.csv'); cte=pd.read_csv('work/sher_cmds_test.csv')
def cmdvec(D,c,legit_only=True):
    v=np.zeros(len(D),bool); cc=c[c.src=='172.16.1.2'] if legit_only else c; v[(cc.sec-D.sec.min()).clip(0,len(D)-1).values]=True; return v
cr=CommandResponse().fit(tr[M].values.astype(float),cmdvec(tr,ctr))
jump,frz=cr.score(T[M].values.astype(float),cmdvec(T,cte))
excl=(T.label!='normal').values
evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
for nm,z in [('unexplained jumps',jump),('unexplained freezes',frz),('jumps OR freezes',jump|frz)]:
    m,det=event_metrics(z,evs,excl,bev)
    print(f'{nm:20s}: events {m["events_detected"]}/{m["n_events"]} delay {m["median_delay_s"]}  false-alarm s {m["false_alarm_seconds_frac"]:.4f}  false ep/day {m["false_episodes_per_day"]:.1f}  benign ops {m["benign_ops_alarmed"]}/{m["n_benign_ops"]}')
    print('     detected:',sorted([n.split(':')[1][:6]+n.split(':')[0] for n,v in det.items() if v]))
np.save('work/sher_cr.npy',np.c_[jump,frz])
