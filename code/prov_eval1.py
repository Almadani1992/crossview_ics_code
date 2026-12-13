import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
A=pd.read_pickle('work/prov_merged.pkl')
MB=[c for c in A.columns if c.startswith('mb.')]
PH=[c for c in A.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
SP=[c for c in PH if any(k in c.lower() for k in ('_sp','sp ','set','override'))]
PV=[c for c in PH if c not in SP]
print('setpoints:',SP); print('process vars:',PV)
# rolling 5-s context for physical (mean) and Modbus (sum)
A=A.sort_values(['recording','sec']).reset_index(drop=True)
Xm=np.log1p(A.groupby('recording')[MB].transform(lambda s:s.rolling(5,min_periods=1).sum()).values)
Xp=A[PH].values.astype(float)
# command-state view
dsp=A.groupby('recording')[SP].diff().abs().fillna(0).gt(0).sum(1)
wreg=[c for c in MB if c.startswith('mb.w_reg') and c!='mb.w_reg1124']+['mb.fc6_q']
wsp=A[[c for c in wreg if c in A]].sum(1)
roll=lambda s,w: s.groupby(A.recording).transform(lambda x:x.rolling(w,min_periods=1,center=True).sum())
unexpl=(dsp>0)&(roll(wsp,11)==0); unexec=(wsp>0)&(roll(dsp,21)==0)
A['cmd_unexplained']=roll(unexpl.astype(int),11); A['cmd_unexecuted']=roll(unexec.astype(int),11)
Xc=A[['cmd_unexplained','cmd_unexecuted']].values.astype(float)
def maxz(tr,te,k=2):
    mu=np.median(tr,0); sd=np.maximum(np.median(np.abs(tr-mu),0)*1.4826,0.1*tr.std(0)+1e-3)
    f=lambda X:np.sort(np.abs((X-mu)/sd),1)[:,-k:].mean(1); st=f(tr); return (f(te)-st.mean())/(st.std()+1e-9)
def iforest(tr,te):
    mu,sd=np.median(tr,0),np.median(np.abs(tr-np.median(tr,0)),0)*1.4826+1e-6
    m=IsolationForest(n_estimators=200,max_samples=4096,random_state=0).fit((tr-mu)/sd)
    st=-m.score_samples((tr-mu)/sd); return (-m.score_samples((te-mu)/sd)-st.mean())/(st.std()+1e-9)
def consistency(tr,te,k=3):
    R=[];Rt=[]
    for j in range(tr.shape[1]):
        o=[i for i in range(tr.shape[1]) if i!=j]; mu,sd=tr[:,o].mean(0),tr[:,o].std(0)+1e-9
        m=Ridge(alpha=1.0).fit((tr[:,o]-mu)/sd,tr[:,j]); rt=tr[:,j]-m.predict((tr[:,o]-mu)/sd); s=np.std(rt)+1e-9
        if np.std(tr[:,j])<1e-9: continue
        R.append(np.abs(te[:,j]-m.predict((te[:,o]-mu)/sd))/s); Rt.append(np.abs(rt)/s)
    R=np.array(R).T; Rt=np.array(Rt).T
    f=lambda X:np.sort(X,1)[:,-k:].mean(1); st=f(Rt); return (f(R)-st.mean())/(st.std()+1e-9)
tr=(A.recording=='benign').values
sub=np.where(tr)[0][::3]   # subsample training seconds for speed
te=(A.recording=='attack').values
sc={'NET':maxz(Xm[sub],Xm[te]),'PHY':iforest(Xp[sub],Xp[te]),'CONS':consistency(Xp[sub],Xp[te]),'CMD':maxz(Xc[sub],Xc[te],k=1)}
sc['sum-z fusion']=sc['NET']+sc['PHY']
sc['CONS+CMD (max)']=np.maximum(sc['CONS'],sc['CMD'])
sc['ours: max(NET,CONS,CMD)']=np.maximum.reduce([sc['NET'],sc['CONS'],sc['CMD']])
T=A[te].reset_index(drop=True); ben=(~T.in_campaign).values
rows=[]
for (c,p),g in T[T.phase!='normal'].groupby(['campaign','phase']):
    pm=((T.campaign==c)&(T.phase==p)).values
    for k,s in sc.items():
        msk=pm|ben; rows.append(dict(campaign=c,phase=p,n=int(pm.sum()),detector=k,auc=roc_auc_score(pm[msk],s[msk])))
P=pd.DataFrame(rows).pivot_table(index=['campaign','phase','n'],columns='detector',values='auc')
pd.set_option('display.width',250); print(P.round(2).to_string())
P.to_csv('work/prov_phase_map_v1.csv')
# false-alarm rate on benign seconds of the attack recording at the threshold that keeps 1% FPR on the benign recording
for k,s in sc.items():
    pass
