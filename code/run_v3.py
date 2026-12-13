import sys; sys.path.insert(0,'code')
from eval_v3 import *
RES={}
# ================= Data4Cyber
A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
NET=[c for c in A.columns if c.startswith('net.')]
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype)!='str']
views={'net':np.log1p(A[NET].clip(lower=0).values.astype(float)),'phy':A[PHY].values.astype(float)}
grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
def d4c_dets(seed=0): return {'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF(seed)),'Consistency':('phy',lambda:Cons(grp,tgt))}
s0=np.where(A.scenario=='S0')[0]
blocks=[];ev=[];clean=[];o=0
for sc in ['S1','S2','S4','S5','S6']:
    idx=np.where(A.scenario==sc)[0]; g=A.iloc[idx].reset_index(drop=True)
    fa=int(np.argmax(g.attack_active.values)); wu=np.arange(min(300,fa-30))
    blocks.append((idx,wu)); m=~g.attack_active.values; m[wu]=False; clean.append(m)
    for ph,gg in g[g.attack_active].groupby('attack_phase'):
        if len(gg)>=60: ev.append((f'{sc}:{ph.replace(sc.lower()+"_","")}',o+gg.index.values))
    o+=len(idx)
clean=np.concatenate(clean)
Ms=[]
for seed in range(5):
    S=run_block(views,d4c_dets(seed),s0,blocks); [add_ours(S,k) for k in (2,3,5)]; M=metrics(S,ev,clean,np.zeros(len(clean),bool)); M['seed']=seed; Ms.append(M)
M=pd.concat(Ms); RES['d4c']=M
print('== Data4Cyber (5 seeds; only the Physical detector is random)')
print(M.groupby('detector')[['detected','n_events','median_delay_s','fa_episodes_per_h','fa_seconds_frac']].mean().round(3).to_string())
print(M[M.seed==0].drop(columns=['n_events','median_delay_s','fa_episodes_per_h','fa_seconds_frac','seed','detected']).set_index('detector').T.to_string())
# ================= ProvICS
P=pd.read_pickle('work/prov_merged.pkl').sort_values(['recording','sec']).reset_index(drop=True)
MB=[c for c in P.columns if c.startswith('mb.')]
PH=[c for c in P.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
views={'net':np.log1p(P.groupby('recording')[MB].transform(lambda s:s.rolling(5,min_periods=1).sum()).values),'phy':P[PH].values.astype(float)}
n=len(PH)
def prov_dets(seed=0): return {'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF(seed)),'Consistency':('phy',lambda:Cons(list(range(n)),list(range(n))))}
valid=((P['mb.pkts']>0)&(P.phys_stale==0)).values
b=np.where((P.recording=='benign').values&valid)[0][::3]
idx=np.where(P.recording=='attack')[0]; g=P.iloc[idx].reset_index(drop=True); vg=valid[idx]
wu=np.where(vg)[0][:3600]   # first hour of valid data in the monitored recording
cs=g[g.campaign!='none'].groupby('campaign').apply(lambda x:(x.index.min(),x.index.max()))
post_c3=np.zeros(len(g),bool); post_c3[cs['C3'][1]+1:cs['C4'][0]]=True
clean=vg&(~g.in_campaign.values)&(~post_c3); clean[wu]=False; clean[:wu.max()+1]=False
ev=[(f'{c}:{p}',gg.index.values) for (c,p),gg in g[g.phase!='normal'].groupby(['campaign','phase']) if len(gg)>=30]
Ms=[]
for seed in range(5):
    S=run_block(views,prov_dets(seed),b,[(idx,wu)]); [add_ours(S,k) for k in (2,3,5)]; M=metrics(S,ev,clean,post_c3); M['seed']=seed
    M['post_C3_alarm_frac']=[ (S[d]>1)[post_c3&vg].mean() for d in M.detector]; Ms.append(M)
M=pd.concat(Ms); RES['prov']=M
print('\n== ProvICS (5 seeds); clean period =',round(clean.sum()/3600,1),'h; post-C3 disturbed period =',round((post_c3&vg).sum()/3600,1),'h')
print(M.groupby('detector')[['detected','n_events','median_delay_s','fa_episodes_per_h','fa_seconds_frac','post_C3_alarm_frac']].mean().round(3).to_string())
print(M[M.seed==0].drop(columns=['n_events','median_delay_s','fa_episodes_per_h','fa_seconds_frac','seed','detected','post_C3_alarm_frac']).set_index('detector').T.to_string())
pd.concat([RES['d4c'].assign(dataset='Data4Cyber'),RES['prov'].assign(dataset='ProvICS')]).to_csv('work/eval_v3.csv',index=False)
