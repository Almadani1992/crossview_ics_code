import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
A=pd.read_pickle('work/d4c_merged.pkl')
A=A[A.scenario!='S1alt'].reset_index(drop=True)
y=A.attack_active.astype(int).values
NET=[c for c in A.columns if c.startswith('net.')]
drop=('Attacker.','Profile.','realtime','phase_seq','.event')
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in drop)]
REF=[c for c in A.columns if c.startswith('Profile.') and c!='Profile.timestamp']; PHY=[c for c in PHY if str(A[c].dtype)!='str']
Xn=np.log1p(A[NET].clip(lower=0).values.astype(float))
Xp=A[PHY].values.astype(float); Xr=A[REF].values.astype(float)
dev=lambda c:c.split('.')[0]
KEY=[c for c in PHY if any(c.endswith(s) for s in ('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
def zfit(tr):
    mu=np.median(tr,0); sd=np.median(np.abs(tr-mu),0)*1.4826+1e-6; return mu,sd
def iforest(tr,te):
    mu,sd=zfit(tr); f=IsolationForest(n_estimators=200,random_state=0).fit((tr-mu)/sd)
    s_tr=-f.score_samples((tr-mu)/sd); s=-f.score_samples((te-mu)/sd)
    return (s-s_tr.mean())/(s_tr.std()+1e-9)
def maxz(tr,te):
    mu=np.median(tr,0); sd=np.maximum(np.median(np.abs(tr-mu),0)*1.4826, 0.1*tr.std(0)+1e-3)
    z=np.abs((te-mu)/sd); ztr=np.abs((tr-mu)/sd)
    s=np.sort(z,1)[:,-2:].mean(1); st=np.sort(ztr,1)[:,-2:].mean(1)
    return (s-st.mean())/(st.std()+1e-9)
def consistency(trP,teP,trR=None,teR=None):
    """predict each KEY variable from other devices' variables (+ optional reference view)"""
    R=[]
    for k in KEY:
        j=PHY.index(k); others=[i for i,c in enumerate(PHY) if dev(c)!=dev(k)]
        Xtr=trP[:,others]; Xte=teP[:,others]
        if trR is not None: Xtr=np.hstack([Xtr,trR]); Xte=np.hstack([Xte,teR])
        mu,sd=Xtr.mean(0),Xtr.std(0)+1e-9
        m=Ridge(alpha=1.0).fit((Xtr-mu)/sd,trP[:,j])
        rtr=trP[:,j]-m.predict((Xtr-mu)/sd); rte=teP[:,j]-m.predict((Xte-mu)/sd)
        R.append(np.abs(rte)/(np.std(rtr)+1e-9))
    R=np.array(R).T
    s=np.sort(R,1)[:,-3:].mean(1)
    return s
res=[]
for scen in sorted(A.scenario.unique()):
    te=(A.scenario==scen).values; tr=(~te)&(y==0)
    sc={}
    sc['NET']=iforest(Xn[tr],Xn[te])
    sc['PHY']=iforest(Xp[tr],Xp[te])
    sc['NET+PHY sum-z']=sc['NET']+sc['PHY']
    sc['NET+PHY concat']=iforest(np.hstack([Xn,Xp])[tr],np.hstack([Xn,Xp])[te])
    sc['CONS (phys)']=consistency(Xp[tr],Xp[te])
    sc['CONS (phys+ref)']=consistency(Xp[tr],Xp[te],Xr[tr],Xr[te])
    yt=y[te]
    for k,s in sc.items():
        auc=roc_auc_score(yt,s) if 0<yt.mean()<1 else np.nan
        # alarm rate on target benign rows at threshold = 99th pct of training-benign score
        res.append(dict(scenario=scen,detector=k,auc=auc))
R=pd.DataFrame(res).pivot(index='detector',columns='scenario',values='auc')
print(R.round(3).to_string())

# ---------- phase-level detectability map
rows=[]
for scen in sorted(A.scenario.unique()):
    if scen=='S0': continue
    te=(A.scenario==scen).values; tr=(A.scenario=='S0').values   # clean benign reference recording only
    if scen=='S3':  # no benign rows in S3: compare with benign rows of the other recordings (cross-recording)
        te=((A.scenario=='S3')|((A.scenario.isin(['S1','S2','S6']))&(y==0))).values
    sc={}
    sc['NET']=maxz(Xn[tr],Xn[te]); sc['NET-IF']=iforest(Xn[tr],Xn[te]); sc['PHY']=iforest(Xp[tr],Xp[te]); sc['PHY-maxz']=maxz(Xp[tr],Xp[te])
    sc['sum-z fusion']=sc['NET']+sc['PHY']
    c=consistency(Xp[tr],Xp[te]); ctr=consistency(Xp[tr],Xp[tr])
    sc['CONS']=(c-ctr.mean())/ctr.std()
    sc['max(NET,CONS)']=np.maximum(sc['NET'],sc['CONS'])
    ph=A.attack_phase.values[te]; yt=y[te]
    for p in sorted(set(ph[yt==1])):
        msk=(ph==p)|(yt==0)
        for k,s in sc.items():
            rows.append(dict(scenario=scen,phase=p.replace(scen.lower()+'_',''),n=int((ph==p).sum()),detector=k,auc=roc_auc_score((ph[msk]==p).astype(int),s[msk])))
P=pd.DataFrame(rows).pivot_table(index=['scenario','phase','n'],columns='detector',values='auc')
print(P.round(3).to_string())
P.to_csv('work/d4c_phase_map_v1.csv')
