import pandas as pd, numpy as np
R='raw/provics'; W='work'
def phys(f):
    p=pd.read_csv(f'{R}/{f}/physical_state.csv').drop(columns=['Unnamed: 0','result','table'],errors='ignore')
    t=pd.to_datetime(p._time,utc=True); p['sec']=((t-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta('1s')).astype(int)
    p=p.drop(columns=['_time']).groupby('sec').mean()
    full=pd.RangeIndex(p.index.min(),p.index.max()+1)
    gap=pd.Series(1,index=p.index).reindex(full).isna().astype(int)
    p=p.reindex(full).ffill(); p.index.name='sec'; p['phys_stale']=gap.values
    return p
out=[]
for rec,f,mb in [('benign','benign48h','prov_mb_benign.csv'),('attack','attack22h','prov_mb_attack.csv')]:
    p=phys(f); m=pd.read_csv(f'{W}/{mb}').set_index('sec'); m.columns=['mb.'+c for c in m.columns]
    d=p.join(m,how='left'); mbc=[c for c in d.columns if c.startswith('mb.')]; d[mbc]=d[mbc].fillna(0)
    d['recording']=rec; out.append(d.reset_index())
A=pd.concat(out,ignore_index=True); mbc=[c for c in A.columns if c.startswith('mb.')]; A[mbc]=A[mbc].fillna(0)
# keep only seconds where the Modbus capture is running
cov=A.groupby('recording').apply(lambda g:(g['mb.pkts']>0).mean()); print('modbus coverage',cov.to_dict())
g=pd.concat([pd.read_csv(f'{R}/attack22h/ground_truth/c{i}_ground_truth.csv') for i in range(1,5)])
toS=lambda s:((pd.to_datetime(s,utc=True)-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta('1s'))
g['s']=toS(g.start); g['e']=toS(g.end)
A['phase']='normal'; A['campaign']='none'
for r in g.itertuples():
    m=(A.recording=='attack')&(A.sec>=r.s)&(A.sec<=r.e); A.loc[m,'phase']=r.sub_phase; A.loc[m,'campaign']=r.campaign[:2]
camp=g.groupby(g.campaign.str[:2]).agg(s=('s','min'),e=('e','max'))
A['in_campaign']=False
for c,r in camp.iterrows(): A.loc[(A.recording=='attack')&(A.sec>=r.s-60)&(A.sec<=r.e+60),'in_campaign']=True
A.to_pickle(f'{W}/prov_merged.pkl'); print(A.shape); print(A[A.recording=='attack'].groupby(['campaign','phase']).size().to_string())
