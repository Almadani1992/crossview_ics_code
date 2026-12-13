"""Unified protocol on three datasets. ProvICS = development set (persistence k chosen there);
Data4Cyber and Sherlock = held-out. Identical settings for all datasets:
 network view = log1p of 5-s rolling sums of per-second packet features; physical view = process/state variables;
 warm-up = first min(3600 s, time to first event - 30 s) of each monitored recording; threshold = 99.5th pct of warm-up;
 alarm episodes merge alarms <= 30 s apart."""
import sys; sys.path.insert(0,'code')
from eval_v3 import *
K_LIST=(2,3,5); SEEDS=range(5)
def netview(df,cols,rec):
    return np.log1p(df.groupby(rec)[cols].transform(lambda s:s.rolling(5,min_periods=1).sum()).clip(lower=0).values.astype(float))
def evaluate_dataset(name,views,dets,fit_i,blocks,events,clean,excl,extra=None):
    Ms=[];Ss=[]
    cache={}
    for seed in SEEDS:
        D=dets(seed)
        if cache: D={'Physical':D['Physical']}
        S=run_block_cached(views,D,fit_i,blocks,cache); [add_ours(S,k) for k in K_LIST]
        M=metrics(S,events,clean,excl); M['seed']=seed
        if extra: 
            for col,fn in extra.items(): M[col]=[fn(S[d]) for d in M.detector]
        Ms.append(M); Ss.append(S)
    M=pd.concat(Ms); M['dataset']=name; return M,Ss[0]
RES=[]
# ---------------- ProvICS (development)
P=pd.read_pickle('work/prov_merged.pkl').sort_values(['recording','sec']).reset_index(drop=True)
MB=[c for c in P.columns if c.startswith('mb.')]; PH=[c for c in P.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
views={'net':netview(P,MB,'recording'),'phy':P[PH].values.astype(float)}; n=len(PH)
dets=lambda seed:{'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF(seed)),'Consistency':('phy',lambda:Cons(list(range(n)),list(range(n))))}
valid=((P['mb.pkts']>0)&(P.phys_stale==0)).values
fit=np.where((P.recording=='benign').values&valid)[0][::3]
idx=np.where(P.recording=='attack')[0]; g=P.iloc[idx].reset_index(drop=True); vg=valid[idx]
first_ev=g.index[g.phase!='normal'].min(); vpos=np.where(vg)[0]; wu=vpos[:min(3600,int((vpos<first_ev-30).sum()))]
cs=g[g.campaign!='none'].groupby('campaign').apply(lambda x:(x.index.min(),x.index.max()))
post=np.zeros(len(g),bool); post[cs['C3'][1]+1:cs['C4'][0]]=True
clean=vg&(~g.in_campaign.values)&(~post); clean[:wu.max()+1]=False
ev=[(f'{c}:{p}',gg.index.values) for (c,p),gg in g[g.phase!='normal'].groupby(['campaign','phase']) if len(gg)>=30]
M,S_prov=evaluate_dataset('ProvICS',views,dets,fit,[(idx,wu)],ev,clean,post,{'post_C3_alarm_frac':lambda s:(s>1)[post&vg].mean()})
RES.append(M)
# ---------------- Data4Cyber (held-out)
A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
NET=[c for c in A.columns if c.startswith('net.')]
PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype)!='str']
views={'net':netview(A,NET,'scenario'),'phy':A[PHY].values.astype(float)}
grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
dets=lambda seed:{'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF(seed)),'Consistency':('phy',lambda:Cons(grp,tgt))}
fit=np.where(A.scenario=='S0')[0]; blocks=[];ev=[];clean=[];o=0
for sc in ['S1','S2','S4','S5','S6']:
    idx=np.where(A.scenario==sc)[0]; gg=A.iloc[idx].reset_index(drop=True)
    fa=int(np.argmax(gg.attack_active.values)); wu=np.arange(min(3600,fa-30))
    blocks.append((idx,wu)); m=(~gg.attack_active.values).copy(); m[:wu.max()+1]=False; clean.append(m)
    for ph,x in gg[gg.attack_active].groupby('attack_phase'):
        if len(x)>=60: ev.append((f'{sc}:{ph.replace(sc.lower()+"_","")}',o+x.index.values))
    o+=len(idx)
clean=np.concatenate(clean)
M,S_d4c=evaluate_dataset('Data4Cyber',views,dets,fit,blocks,ev,clean,np.zeros(len(clean),bool)); RES.append(M)
# ---------------- Sherlock 01-Basic (held-out)
H=pd.read_pickle('work/sher_merged.pkl')
NETH=[c for c in H.columns if c.startswith('net.')]
ST=[c for c in H.columns if c.startswith('st.') and H[c].std()>0]
cont=[c for c in ST if c.split(':')[-1] in ('voltage','voltage_angle','active_power','reactive_power','current_from','current_to','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')]
views={'net':netview(H,NETH,'split'),'phy':H[ST].values.astype(float)}
grpH=[c.split(':')[0] for c in ST]; tgtH=[ST.index(c) for c in cont]
dets=lambda seed:{'Network':('net',lambda:MaxZ()),'Physical':('phy',lambda:IF(seed)),'Consistency':('phy',lambda:Cons(grpH,tgtH))}
fit=np.where(H.split=='train')[0][::3]
idx=np.where(H.split=='test')[0]; gh=H.iloc[idx].reset_index(drop=True)
first=gh.index[gh.label!='normal'].min(); wu=np.arange(min(3600,first-30))
clean=(gh.label=='normal').values.copy(); clean[:wu.max()+1]=False
ev=[(e,x.index.values) for e,x in gh[gh.label=='attack'].groupby('event')]
bev=[(e,x.index.values) for e,x in gh[gh.label=='benign_event'].groupby('event')]
excl=(gh.label.isin(['recovery','benign_event'])).values
def benign_event_alarms(s):  # fraction of benign operator events that raise an alarm
    a=s>1; return np.mean([a[i].any() for _,i in bev])
M,S_sher=evaluate_dataset('Sherlock',views,dets,fit,[(idx,wu)],ev,clean,excl,{'benign_events_alarmed':benign_event_alarms}); RES.append(M)
R=pd.concat(RES); R.to_csv('work/eval_v4.csv',index=False)
pd.set_option('display.width',260)
cols=['detected','n_events','median_delay_s','fa_episodes_per_h','fa_seconds_frac','post_C3_alarm_frac','benign_events_alarmed']
print(R.groupby(['dataset','detector'])[[c for c in cols if c in R]].mean().round(3).to_string())
import pickle; pickle.dump({'prov':S_prov,'d4c':S_d4c,'sher':S_sher},open('work/scores_v4.pkl','wb'))
