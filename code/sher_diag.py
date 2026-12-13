import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *
A=pd.read_pickle('work/sher_merged.pkl')
ST=[c for c in A.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if A[c].std()>0]
MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
tgt=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]; grp=[c.split(':')[0] for c in ST]
Xs=A[ST].values.astype(float); tr=np.where(A.recording=='train')[0]; te=np.where(A.recording=='test')[0]
con=Consistency(grp,tgt,sparse=2,floor=0.05).fit(Xs[tr[::3]]); R=con.residuals(Xs[te])
names=[ST[j] for j,*_ in con.M]
for h in [1,3,4,5,7,10]:
    r=pd.Series(np.median(R[h*3600:(h+1)*3600],0),index=names).sort_values(ascending=False).head(4)
    print('hour',h,{k:round(v,1) for k,v in r.items()})
# relations of the worst ones
for nm in ['bus.1:active_power','line.0:active_power_from']:
    if nm in names:
        j,o,mu,sd,m,e=con.M[names.index(nm)]; nzi=np.flatnonzero(m.coef_); print(nm,'<-',[(ST[o[i]],round(m.coef_[i]/sd[i],3)) for i in nzi])
pd.to_pickle((names,R),'work/sher_diag.pkl')
