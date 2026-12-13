"""Event-level detection and false-alarm burden, Data4Cyber and ProvICS.
Each detector is fit on the first 70% of the clean benign recording; scores are scaled so that
1.0 is the 99.5th percentile on the last 30% of that recording (held-out calibration)."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
class MaxZ:
    def __init__(s,k=2): s.k=k
    def fit(s,X): s.mu=np.median(X,0); s.sd=np.maximum(np.median(np.abs(X-s.mu),0)*1.4826,0.1*X.std(0)+1e-3); return s
    def score(s,X): return np.sort(np.abs((X-s.mu)/s.sd),1)[:,-s.k:].mean(1)
class IF:
    def fit(s,X):
        s.mu=np.median(X,0); s.sd=np.median(np.abs(X-s.mu),0)*1.4826+1e-6
        s.m=IsolationForest(n_estimators=200,max_samples=min(4096,len(X)),random_state=0).fit((X-s.mu)/s.sd); return s
    def score(s,X): return -s.m.score_samples((X-s.mu)/s.sd)
class Cons:
    def __init__(s,groups,targets,k=3): s.g=np.asarray(groups); s.t=targets; s.k=k
    def fit(s,X):
        s.M=[]
        for j in s.t:
            if X[:,j].std()<1e-9: continue
            o=np.where(s.g!=s.g[j])[0]; mu,sd=X[:,o].mean(0),X[:,o].std(0)+1e-9
            m=Ridge(alpha=1.0).fit((X[:,o]-mu)/sd,X[:,j]); e=np.std(X[:,j]-m.predict((X[:,o]-mu)/sd))+1e-9
            s.M.append((j,o,mu,sd,m,e))
        return s
    def score(s,X):
        R=np.array([np.abs(X[:,j]-m.predict((X[:,o]-mu)/sd))/e for j,o,mu,sd,m,e in s.M]).T
        return np.sort(R,1)[:,-s.k:].mean(1)
def scale(c,t):
    lo,hi=np.median(c),np.percentile(c,99.5); return (t-lo)/(hi-lo+1e-9),(c-lo)/(hi-lo+1e-9)
def evaluate(views,dets,fit_i,cal_i,test_i,events,ben_mask,secs):
    T={};C={}
    for dn,(v,fac) in dets.items():
        X=views[v]; m=fac().fit(X[fit_i]); T[dn],C[dn]=scale(m.score(X[cal_i]),m.score(X[test_i]))
    # baseline fusion: sum of scaled network+physical scores, re-thresholded on calibration
    T['Score fusion (sum)'],C['Score fusion (sum)']=scale(C['Network']+C['Physical'],T['Network']+T['Physical'])
    # proposed: alarm if any of network / consistency views alarms
    T['Ours (Network OR Consistency)']=np.maximum(T['Network'],T['Consistency']); C['Ours (Network OR Consistency)']=np.maximum(C['Network'],C['Consistency'])
    rows=[]
    for dn in T:
        a=T[dn]>1.0
        hours=ben_mask.sum()/3600; far=a[ben_mask].sum()/hours
        det=[];delay=[]
        for lab,idx in events:
            hit=np.where(a[idx])[0]; det.append(len(hit)>0); delay.append(hit[0] if len(hit) else np.nan)
        rows.append(dict(detector=dn,events_detected=f'{sum(det)}/{len(det)}',recall=np.mean(det),
             median_delay_s=np.nanmedian(delay) if any(det) else np.nan,false_alarms_per_hour=far,
             benign_alarm_frac=a[ben_mask].mean(), **{lab:int(d) for (lab,_),d in zip(events,det)}))
    return pd.DataFrame(rows)

# ---------------- Data4Cyber
A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
y=A.attack_active.values.astype(bool)
NET=[c for c in A.columns if c.startswith('net.')]
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype)!='str']
views={'net':np.log1p(A[NET].clip(lower=0).values.astype(float)),'phy':A[PHY].values.astype(float)}
grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
dets={'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF()),'Consistency':('phy',lambda:Cons(grp,tgt))}
s0=np.where(A.scenario=='S0')[0]; cut=int(len(s0)*0.7)
test=np.where(A.scenario!='S0')[0]; At=A.iloc[test].reset_index(drop=True)
ev=[]
for (sc,ph),g in At[At.attack_active].groupby(['scenario','attack_phase']):
    if len(g)>=60: ev.append((f'{sc}:{ph.replace(sc.lower()+"_","")}',g.index.values))
ben=(~At.attack_active).values
R1=evaluate(views,dets,s0[:cut],s0[cut:],test,ev,ben,None); R1.insert(0,'dataset','Data4Cyber')
# ---------------- ProvICS
P=pd.read_pickle('work/prov_merged.pkl').sort_values(['recording','sec']).reset_index(drop=True)
MB=[c for c in P.columns if c.startswith('mb.')]
PH=[c for c in P.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
Xm=np.log1p(P.groupby('recording')[MB].transform(lambda s:s.rolling(5,min_periods=1).sum()).values)
views={'net':Xm,'phy':P[PH].values.astype(float)}
dets={'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF()),'Consistency':('phy',lambda:Cons(list(range(len(PH))),list(range(len(PH)))))}
b=np.where(P.recording=='benign')[0]; cut=int(len(b)*0.7)
fit=b[:cut][::3]; cal=b[cut:]
test=np.where(P.recording=='attack')[0]; Pt=P.iloc[test].reset_index(drop=True)
ev=[(f'{c}:{p}',g.index.values) for (c,p),g in Pt[Pt.phase!='normal'].groupby(['campaign','phase']) if len(g)>=30]
ben=(~Pt.in_campaign).values
R2=evaluate(views,dets,fit,cal,test,ev,ben,None); R2.insert(0,'dataset','ProvICS')
pd.set_option('display.width',250)
for R in (R1,R2):
    print(R[['dataset','detector','events_detected','recall','median_delay_s','false_alarms_per_hour','benign_alarm_frac']].round(3).to_string(index=False))
    print(R.drop(columns=['recall','median_delay_s','false_alarms_per_hour','benign_alarm_frac','dataset']).set_index('detector').T.to_string()); print()
pd.concat([R1,R2]).to_csv('work/alarm_eval_v1.csv',index=False)
