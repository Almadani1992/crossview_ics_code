"""Unified evaluation of all detectors on Data4Cyber, ProvICS and Sherlock.
Protocol: detectors are fit on benign data of a separate (training) recording; the alarm threshold of each detector is
set on a benign warm-up at the start of each monitored recording (99.5th percentile)."""
import pandas as pd, numpy as np, warnings, sys, json; warnings.filterwarnings('ignore')
sys.path.insert(0,'code'); from common import *; from explain import CommandResponse
def discrete_cols(D,cols): return [c for c in cols if set(np.unique(D[c].dropna().values)).issubset({0,1,0.0,1.0,True,False})]
def config_valid(Xd_fit,Xd_mon,wu_idx):
    """consistency model is only trusted in configurations seen while fitting or during the warm-up"""
    if Xd_fit.shape[1]==0: return np.ones(len(Xd_mon),bool)
    known={tuple(r) for r in np.unique(np.r_[Xd_fit,Xd_mon[wu_idx]],axis=0)}
    return np.array([tuple(r) in known for r in Xd_mon])
def run_block(name,Xn,Xp,grp,tgt,fit,blocks,events,bevents,excl,cmd_fit,cmd_mon,Xd_fit,Xd,seeds=(0,1,2)):
    """blocks: list of (index array into rows of monitored data, warm-up positions) -- concatenated in order"""
    net=MaxZ().fit(Xn[fit]); con=Consistency(grp,tgt).fit(Xp[fit])
    ifs=[IF(seed=s).fit(Xp[fit]) for s in seeds]
    cr=CommandResponse().fit(Xp[fit],cmd_fit)
    Z={k:[] for k in ['Network','Physical (IF)','Score fusion (sum)','Consistency','Command-response (freeze)','_net999','_con999']}
    for idx,wu in blocks:
        sn=net.score(Xn[idx]); sp=np.mean([m.score(Xp[idx]) for m in ifs],0); sc=con.score(Xp[idx])
        zn,zp,zc=scale(sn[wu],sn),scale(sp[wu],sp),scale(sc[wu],sc)
        f=zn+zp; zf=scale(f[wu],f)
        valid=config_valid(Xd_fit,Xd[idx],wu); zc=np.where(valid,zc,0)
        _,frz=cr.score(Xp[idx],cmd_mon[idx]); frz=frz.astype(float)*2
        zn9=scale(sn[wu],sn,q=CFG['q_ours']); zc9=np.where(valid,scale(sc[wu],sc,q=CFG['q_ours']),0)
        for k,v in zip(Z,[zn,zp,zf,zc,frz,zn9,zc9]): Z[k].append(v)
    Z={k:np.concatenate(v) for k,v in Z.items()}
    # each component at a stricter threshold (99.9th pct) so that the union keeps the overall false-alarm budget
    n9,c9,fr=Z.pop('_net999'),Z.pop('_con999'),Z['Command-response (freeze)']
    Z['Ours: Network OR Consistency OR Command-response']=np.maximum.reduce([n9,c9,fr])
    Z['Ablation: without Network']=np.maximum(c9,fr); Z['Ablation: without Consistency']=np.maximum(n9,fr); Z['Ablation: without Command-response']=np.maximum(n9,c9)
    rows=[]
    for k,z in Z.items():
        m,det=event_metrics(z>1,events,excl,bevents); m.update(dataset=name,detector=k,detected=[n for n,v in det.items() if v]); rows.append(m)
    return pd.DataFrame(rows),Z

CFG={'q_ours':99.9}
def shift_rows(X,idx,k):
    '''delay (k>0) or advance (k<0) the rows idx of X by k seconds, holding the edge value'''
    if k==0: return X
    X=X.copy(); seg=X[idx]
    seg=np.r_[np.repeat(seg[:1],k,0),seg[:-k]] if k>0 else np.r_[seg[-k:],np.repeat(seg[-1:],-k,0)]
    X[idx]=seg; return X
def evaluate(shift=0,wu_mult=1.0,q_ours=99.9,q_one=99.5,sher_vantage='all'):
    """shift: clock offset (s) applied to the network view and command times of the monitored recordings;
    wu_mult: warm-up length multiplier; q_ours / q_one: alarm quantiles for the combined / single detectors"""
    global scale
    CFG['q_ours']=q_ours
    import common as _c
    scale=lambda c,x,q=None:_c.scale(c,x,q if q is not None else q_one)
    A=pd.read_pickle('work/d4c_merged.pkl'); A=A[A.scenario!='S1alt'].reset_index(drop=True)
    NET=[c for c in A.columns if c.startswith('net.')]
    PHY=[c for c in A.columns if '.' in c and not c.startswith('net.') and not any(k in c for k in ('Attacker.','Profile.','realtime','phase_seq','.event')) and str(A[c].dtype) not in ('str','object','string')]
    Xn=np.log1p(A[NET].clip(lower=0).values.astype(float)); Xp=A[PHY].values.astype(float)
    grp=[c.split('.')[0] for c in PHY]; tgt=[i for i,c in enumerate(PHY) if c.endswith(('.p_sum3','.q_sum3','.i_sum3','soc_value','price_eur_per_kwh'))]
    DC=discrete_cols(A,PHY); Xd=A[DC].values.astype(float)
    cmd=((A['net.mb_write']>0)&(A['net.mb_req_nondms']==0)).values
    for _sc in ['S1','S2','S4','S5','S6']:
        _i=np.where(A.scenario==_sc)[0]; Xn=shift_rows(Xn,_i,shift); cmd=shift_rows(cmd[:,None],_i,shift)[:,0]
    s0=np.where(A.scenario=='S0')[0]; fit=s0[:int(len(s0)*.7)]
    blocks=[];evs=[];excl=[];off=0
    for sc in ['S1','S2','S4','S5','S6']:
        idx=np.where(A.scenario==sc)[0]; g=A.iloc[idx].reset_index(drop=True); fa=int(np.argmax(g.attack_active.values))
        wu=np.arange(min(int(300*wu_mult),fa-1)); blocks.append((idx,wu))
        for ph,gg in g[g.attack_active].groupby('attack_phase'):
            if len(gg)>=60: evs.append((f'{sc}:{ph.replace(sc.lower()+"_","")}',off+gg.index.min(),off+gg.index.max()))
        e=g.attack_active.values.copy(); e[wu]=True; excl.append(e); off+=len(idx)
    R1,Z1=run_block('Data4Cyber',Xn,Xp,grp,tgt,fit,blocks,evs,[],np.concatenate(excl),cmd[fit],cmd,Xd[fit],Xd)
    # ============ ProvICS
    P=pd.read_pickle('work/prov_merged.pkl').sort_values(['recording','sec']).reset_index(drop=True)
    MB=[c for c in P.columns if c.startswith('mb.')]
    PH=[c for c in P.columns if c not in MB+['sec','recording','phase','campaign','in_campaign','phys_stale']]
    Xn=np.log1p(P.groupby('recording')[MB].transform(lambda s:s.rolling(5,min_periods=1).sum()).values); Xp=P[PH].values.astype(float)
    w=[c for c in MB if c.startswith('mb.w_reg') and c!='mb.w_reg1124']; cmd=(P[w].sum(1)>0).values
    _i=np.where(P.recording=='attack')[0]; Xn=shift_rows(Xn,_i,shift); cmd=shift_rows(cmd[:,None],_i,shift)[:,0]
    b=np.where(P.recording=='benign')[0]; fit=b[:int(len(b)*.7)][::3]
    idx=np.where(P.recording=='attack')[0]; g=P.iloc[idx].reset_index(drop=True); wu=np.arange(int(3600*wu_mult))
    evs=[(f'{c}:{p}',gg.index.min(),gg.index.max()) for (c,p),gg in g[g.phase!='normal'].groupby(['campaign','phase']) if len(gg)>=30]
    excl=g.in_campaign.values.copy(); excl[wu]=True
    c3=g.index[g.campaign=='C3'].max(); c4=g.index[g.campaign=='C4'].min()
    excl_dmg=excl.copy(); excl_dmg[c3:c4]=True     # variant: exclude the documented post-sabotage period
    DCp=discrete_cols(P,PH); Xd=P[DCp].values.astype(float)
    R2,Z2=run_block('ProvICS',Xn,Xp,list(range(len(PH))),list(range(len(PH))),fit,[(idx,wu)],evs,[],excl,cmd[fit],cmd,Xd[fit],Xd)
    rows=[]
    for k,z in Z2.items():
        m,_=event_metrics(z>1,evs,excl_dmg,[]); m.update(dataset='ProvICS (post-sabotage period excluded)',detector=k); rows.append(m)
    R2b=pd.DataFrame(rows)
    # ============ Sherlock
    S=pd.read_pickle('work/sher_merged.pkl')
    NET=[c for c in S.columns if c.startswith('net.') and 'ip_new_ipmac' not in c]
    if sher_vantage!='all': NET=[c for c in NET if c.startswith('net.'+sher_vantage+'.')]
    ST=[c for c in S.columns if not c.startswith('net.') and c not in ('sec','recording','label','event','window')]; ST=[c for c in ST if S[c].std()>0]
    MEAS=('active_power','reactive_power','current_from','current_to','voltage','voltage_from','voltage_to','active_power_from','reactive_power_from','active_power_to','reactive_power_to')
    Mi=[i for i,c in enumerate(ST) if c.split(':')[1] in MEAS]
    Xn=np.log1p(S.groupby('recording')[NET].transform(lambda s:s.rolling(5,min_periods=1).sum()).values)
    Xp=S[ST].values.astype(float); grp=[c.split(':')[0] for c in ST]
    ctr=pd.read_csv('work/sher_cmds_train.csv'); cte=pd.read_csv('work/sher_cmds_test.csv')
    cmd=np.zeros(len(S),bool)
    for rec,c in [('train',ctr),('test',cte)]:
        base=S.index[S.recording==rec].min(); s0=S.sec[S.recording==rec].min(); cc=c[c.src=='172.16.1.2']
        cmd[base+(cc.sec-s0).clip(0,(S.recording==rec).sum()-1).values]=True
    _i=np.where(S.recording=='test')[0]; Xn=shift_rows(Xn,_i,shift); cmd=shift_rows(cmd[:,None],_i,shift)[:,0]
    tr=np.where(S.recording=='train')[0]; fit=tr[:int(len(tr)*.7)][::2]
    idx=np.where(S.recording=='test')[0]; T=S.iloc[idx].reset_index(drop=True); wu=np.arange(int(3600*wu_mult))
    evs=[(ev,g.index.min(),g.index.max()) for ev,g in T[(T.event!='')&(T.label!='benign_op')].groupby('event')]
    bev=[(ev,g.index.min(),g.index.max()) for ev,g in T[T.label=='benign_op'].groupby('event')]
    excl=(T.label!='normal').to_numpy(copy=True); excl[wu]=True
    DCs=[c for c in ST if c.split(':')[1] in ('closed','connected','is_closed','is_connected','target_active_power','target_reactive_power')]
    Xd=S[DCs].values.astype(float)
    # command-response uses measurement variables only
    class Sub:
        pass
    XpM=Xp[:,Mi]
    net=None
    R3,Z3=run_block('Sherlock',Xn,Xp,grp,Mi,fit,[(idx,wu)],evs,bev,excl,cmd[fit],cmd,Xd[fit],Xd)
    CMDF=[i for i,c in enumerate(NET) if any(k in c for k in ('asdu_command','n_cmd_src','.cot6','.cot7','.cot10','i_frame'))]
    keep=[i for i in range(len(NET)) if i not in CMDF]
    rogue=np.zeros(len(S))
    for rec,c in [('train',ctr),('test',cte)]:
        base=S.index[S.recording==rec].min(); s0=S.sec[S.recording==rec].min(); cc=c[(c.src!='172.16.1.2')&((c.vp==sher_vantage) if sher_vantage!='all' else True)]
        np.add.at(rogue,base+(cc.sec-s0).clip(0,(S.recording==rec).sum()-1).values,1)
    rogue=pd.Series(rogue).groupby(S.recording.values).transform(lambda x:x.rolling(5,min_periods=1).sum()).values
    rogue=shift_rows(rogue[:,None],np.where(S.recording=='test')[0],shift)[:,0]
    # full view (+ rogue-command count) outside command windows; inside a legitimate command window, only traffic that the
    # command does not explain (ARP, SYN, resets, non-IEC-104 traffic, rogue commands) is scored
    EXPL=('asdu_','n_cmd_src','.cot','i_frame','s_frame','u_frame','.pkts','.bytes','.tcp','n_hosts','n_pairs','n_conns')
    keep=[i for i,c in enumerate(NET) if not any(k in c for k in EXPL)]
    Xf=np.c_[Xn,np.log1p(rogue)]; Xr=np.c_[Xn[:,keep],np.log1p(rogue)]
    nf=MaxZ().fit(Xf[fit]); nr=MaxZ().fit(Xr[fit]); sf=nf.score(Xf[idx]); sr=nr.score(Xr[idx])
    near=np.zeros(len(idx),bool)
    for t in np.where(cmd[idx])[0]: near[max(0,t-5):t+31]=True
    Z3['Network (command-aware)']=np.where(near,scale(sr[wu],sr),scale(sf[wu],sf))
    net999=np.where(near,scale(sr[wu],sr,q=q_ours),scale(sf[wu],sf,q=q_ours))
    sc=Consistency(grp,Mi).fit(Xp[fit]).score(Xp[idx]); con999=np.where(config_valid(Xd[fit],Xd[idx],wu),scale(sc[wu],sc,q=q_ours),0)
    # freeze check on measurement variables only (switch states are legitimately static)
    cr=CommandResponse().fit(XpM[fit],cmd[fit]); _,frz=cr.score(XpM[idx],cmd[idx]); Z3['Command-response (freeze)']=frz*2.0
    fr=Z3['Command-response (freeze)']
    Z3['Ours: Network OR Consistency OR Command-response']=np.maximum.reduce([net999,con999,fr])
    Z3['Ablation: without Network']=np.maximum(con999,fr); Z3['Ablation: without Consistency']=np.maximum(net999,fr); Z3['Ablation: without Command-response']=np.maximum(net999,con999)
    sfull=nf.score(Xf[idx]); Z3['Ablation: plain network (not command-aware)']=np.maximum.reduce([scale(Xn_plain_wu:=sfull[wu],sfull,q=q_ours),con999,fr])
    rows=[]
    for k,z in Z3.items():
        m,det=event_metrics(z>1,evs,excl,bev); m.update(dataset='Sherlock',detector=k,detected=[n for n,v in det.items() if v]); rows.append(m)
    R3=pd.DataFrame(rows)
    R=pd.concat([R1,R2,R2b,R3],ignore_index=True)
    return R,dict(Z1=Z1,Z2=Z2,Z3=Z3)
if __name__=='__main__':
    R,Zs=evaluate()
    cols=['dataset','detector','events_detected','n_events','median_delay_s','false_episodes_per_day','false_alarm_seconds_frac','benign_ops_alarmed','n_benign_ops']
    pd.set_option('display.width',250); print(R[cols].round(4).to_string(index=False))
    R.to_csv('work/final_eval_v1.csv',index=False)
    pd.to_pickle(Zs,'work/final_scores_v1.pkl')
