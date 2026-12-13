"""Same as alarm_eval.py but the alarm threshold is re-calibrated on a short benign warm-up at the
start of each monitored recording (deployment-style calibration). Also tests consistency on 10-s changes."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
exec(open('code/alarm_eval.py').read().split('# ---------------- Data4Cyber')[0])
def evaluate_w(views,dets,fit_i,test_blocks,events,ben_mask,n_test):
    """test_blocks: list of (test_index_array_into_views, warmup_positions_within_block, offset_in_test)"""
    T={dn:np.zeros(n_test) for dn in dets}; 
    for dn,(v,fac) in dets.items():
        X=views[v]; m=fac().fit(X[fit_i])
        for idx,wu,off in test_blocks:
            s=m.score(X[idx]); c=s[wu]; T[dn][off:off+len(idx)]=(s-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9)
    T['Score fusion (sum)']=np.zeros(n_test)
    for idx,wu,off in test_blocks:
        s=T['Network'][off:off+len(idx)]+T['Physical'][off:off+len(idx)]; c=s[wu]
        T['Score fusion (sum)'][off:off+len(idx)]=(s-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9)
    T['Ours (Network OR Consistency)']=np.maximum(T['Network'],T['Consistency'])
    if 'Consistency-Δ' in T: T['Ours (Network OR Consistency-Δ)']=np.maximum(T['Network'],T['Consistency-Δ'])
    warm=np.zeros(n_test,bool)
    for idx,wu,off in test_blocks: warm[off+np.asarray(wu)]=True
    bm=ben_mask&~warm
    rows=[]
    for dn,s in T.items():
        a=s>1.0; far=a[bm].sum()/(bm.sum()/3600)
        det=[a[i].any() for _,i in events]; dl=[np.where(a[i])[0][0] for _,i in events if a[i].any()]
        rows.append(dict(detector=dn,events_detected=f'{sum(det)}/{len(det)}',median_delay_s=np.median(dl) if dl else np.nan,
                         false_alarms_per_hour=round(far,1),benign_alarm_frac=round(a[bm].mean(),3),**{l:int(d) for (l,_),d in zip(events,det)}))
    return pd.DataFrame(rows)
def diff(X,groups_rec,lag=10):
    D=pd.DataFrame(X).groupby(groups_rec).diff(lag).fillna(0).values; return D
# ---- Data4Cyber
A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
NET=[c for c in A.columns if c.startswith('net.')]
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype)!='str']
Xp=A[PHY].values.astype(float)
views={'net':np.log1p(A[NET].clip(lower=0).values.astype(float)),'phy':Xp,'dphy':np.hstack([Xp,diff(Xp,A.scenario.values)])}
grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
dets={'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF()),'Consistency':('phy',lambda:Cons(grp,tgt)),
      'Consistency-Δ':('dphy',lambda:Cons(grp+[g+'_d' for g in grp],[len(PHY)+t for t in tgt]))}
s0=np.where(A.scenario=='S0')[0]
blocks=[];off=0;ben=[];evs=[]
WU=300
for sc in ['S1','S2','S4','S5','S6']:     # S3 has no benign warm-up: excluded from this protocol
    idx=np.where(A.scenario==sc)[0]; g=A.iloc[idx].reset_index(drop=True)
    first_att=np.argmax(g.attack_active.values); wu=np.arange(min(WU,first_att-1))
    blocks.append((idx,wu,off)); ben+=list(~g.attack_active.values)
    for ph,gg in g[g.attack_active].groupby('attack_phase'):
        if len(gg)>=60: evs.append((f'{sc}:{ph.replace(sc.lower()+"_","")}',off+gg.index.values))
    off+=len(idx)
R1=evaluate_w(views,dets,s0,blocks,evs,np.array(ben),off); R1.insert(0,'dataset','Data4Cyber')
# ---- ProvICS
P=pd.read_pickle('work/prov_merged.pkl').sort_values(['recording','sec']).reset_index(drop=True)
MB=[c for c in P.columns if c.startswith('mb.')]
PH=[c for c in P.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
Xp=P[PH].values.astype(float)
views={'net':np.log1p(P.groupby('recording')[MB].transform(lambda s:s.rolling(5,min_periods=1).sum()).values),'phy':Xp,
       'dphy':np.hstack([Xp,diff(Xp,P.recording.values)])}
n=len(PH)
dets={'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF()),'Consistency':('phy',lambda:Cons(list(range(n)),list(range(n)))),
      'Consistency-Δ':('dphy',lambda:Cons(list(range(n))*2,list(range(n,2*n))))}
b=np.where(P.recording=='benign')[0][::3]
idx=np.where(P.recording=='attack')[0]; g=P.iloc[idx].reset_index(drop=True)
wu=np.arange(3600)          # first hour of the monitored recording (attacks start ~4.8 h later)
evs=[(f'{c}:{p}',gg.index.values) for (c,p),gg in g[g.phase!='normal'].groupby(['campaign','phase']) if len(gg)>=30]
R2=evaluate_w(views,dets,b,[(idx,wu,0)],evs,(~g.in_campaign).values,len(idx)); R2.insert(0,'dataset','ProvICS')
pd.set_option('display.width',250)
for R in (R1,R2): print(R[['dataset','detector','events_detected','median_delay_s','false_alarms_per_hour','benign_alarm_frac']].to_string(index=False)); print()
print(R2.drop(columns=['dataset','median_delay_s','false_alarms_per_hour','benign_alarm_frac']).set_index('detector').T.to_string())
pd.concat([R1,R2]).to_csv('work/alarm_eval_v2.csv',index=False)

# where do the ProvICS false alarms fall? pre-attack clean period vs between campaigns
c1=g.index[g.campaign=='C1'].min()
pre=(np.arange(len(g))>=3600)&(np.arange(len(g))<c1-60)
between=(~g.in_campaign.values)&(np.arange(len(g))>=c1)
T={}
for dn,(v,fac) in dets.items():
    X=views[v]; m=fac().fit(X[b]); s=m.score(X[idx]); c=s[wu]; T[dn]=(s-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9)
for dn,s in T.items():
    a=s>1
    print(f'{dn:16s} pre-attack clean: {a[pre].sum()/(pre.sum()/3600):7.1f}/h ({pre.sum()/3600:.1f} h)   between campaigns: {a[between].sum()/(between.sum()/3600):7.1f}/h ({between.sum()/3600:.1f} h)')
seg=np.full(len(g),'',object); cs=g[g.campaign!='none'].groupby('campaign').apply(lambda x:(x.index.min(),x.index.max()))
bounds=[('pre-C1',3600,cs['C1'][0])]+[(f'after {k}',cs[k][1],(cs[n][0] if n else len(g))) for k,n in zip(['C1','C2','C3','C4'],['C2','C3','C4',None])]
a=T['Consistency']>1
for lab,s,e in bounds:
    s=int(s)+60; e=int(e)-60
    if e<=s: continue
    blk=a[s:e]; h=(e-s)/3600
    # alarm fraction in successive 30-min blocks
    q=[round(blk[i:i+1800].mean(),2) for i in range(0,len(blk),1800)]
    print(f'{lab:10s} {h:4.1f} h  alarm frac per 30 min: {q}')
