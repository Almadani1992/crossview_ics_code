"""Per-second Modbus semantic features for ProvICS (M3)."""
import orjson, sys, collections, pandas as pd
src=sys.argv[1]; out=sys.argv[2]
C=collections.defaultdict(collections.Counter); S=collections.defaultdict(lambda: collections.defaultdict(set))
with open(src,'rb') as f:
    for line in f:
        if line.startswith(b'{"index"'): continue
        L=orjson.loads(line)['layers']
        t=int(float(L['frame_time_epoch'][0])); c=C[t]; s=S[t]
        sp=int(L['tcp_srcport'][0]); dp=int(L['tcp_dstport'][0]); a=L['ip_src'][0]; b=L['ip_dst'][0]
        c['pkts']+=1; req = dp==502
        c['req' if req else 'rsp']+=1
        s['pairs'].add((a,b)); s['conns'].add((a,sp) if req else (b,dp))
        if req: s['clients'].add(a)
        fcs=L.get('modbus_func_code')
        if fcs:
            fc=int(fcs[0]); c[f'fc{fc}_{"q" if req else "r"}']+=1
            if fc>=128: c['exception']+=1
            ref=L.get('modbus_reference_num')
            if req and ref:
                r=int(ref[0]); s['regs'].add((fc,r))
                if fc in (5,6,15,16): c['write']+=1; c[f'w_reg{r}']+=1
        else: c['no_pdu']+=1
for t,s in S.items():
    c=C[t]; c['n_pairs']=len(s['pairs']); c['n_conns']=len(s['conns']); c['n_clients']=len(s['clients']); c['n_regs']=len(s['regs'])
df=pd.DataFrame.from_dict(C,orient='index').fillna(0).sort_index(); df.index.name='sec'
df.to_csv(out); print(out, df.shape); print(df.sum().sort_values(ascending=False).head(40).astype(int).to_dict())
