import pandas as pd, numpy as np, os
ROOT='raw/d4c/data4cyber_dataset'; W='work'
out=[]
for scen in sorted(os.listdir(ROOT)):
    if not scen.startswith('S'): continue
    d=pd.read_csv(f'{ROOT}/{scen}/dataset.csv')
    t=pd.to_datetime(d.timestamp,utc=True); d['sec']=((t-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta('1s')).astype(int)
    n=pd.read_csv(f'{W}/d4c_net_{scen}.csv').set_index('sec')
    n.columns=['net.'+c for c in n.columns]
    m=d.merge(n,left_on='sec',right_index=True,how='left')
    m['scenario']=scen.split('_')[0]+('alt' if 'alt' in scen else '')
    out.append(m)
A=pd.concat(out,ignore_index=True)
netc=[c for c in A.columns if c.startswith('net.')]; A[netc]=A[netc].fillna(0)
A.to_pickle(f'{W}/d4c_merged.pkl')
print(A.shape); print(A.groupby('scenario').agg(n=('sec','size'),att=('attack_active','mean'),netpk=('net.pkts','mean')))
print('non-numeric:', [c for c in A.columns if A[c].dtype==object][:20])
