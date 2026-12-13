import gzip, orjson, dpkt, socket, collections, numpy as np, pandas as pd, json
R='raw/sherlock/01-Basic'; W='work'
def state(f):
    rows={}
    with gzip.open(f) as fh:
        for line in fh:
            r=orjson.loads(line); rows[int(r['timestamp'])]={k:(float(v) if not isinstance(v,bool) else float(v)) for k,v in r['state'].items() if isinstance(v,(int,float,bool))}
    d=pd.DataFrame.from_dict(rows,orient='index').sort_index()
    d=d.reindex(pd.RangeIndex(d.index.min(),d.index.max()+1)).ffill(); d.index.name='sec'; return d
def mac(b): return ':'.join('%02x'%x for x in b)
def ip(b):
    try: return socket.inet_ntoa(b)
    except Exception: return ''
def net(f,known_pairs=None):
    C=collections.defaultdict(collections.Counter); S=collections.defaultdict(lambda:collections.defaultdict(set)); pairs=set()
    with open(f,'rb') as fh:
        rd=dpkt.pcap.Reader(fh)
        for ts,buf in rd:
            t=int(ts); c=C[t]; s=S[t]; c['pkts']+=1; c['bytes']+=len(buf)
            try: e=dpkt.ethernet.Ethernet(buf)
            except Exception: c['bad']+=1; continue
            if isinstance(e.data,dpkt.arp.ARP):
                a=e.data; c['arp']+=1; c['arp_reply']+=a.op==2; pr=(ip(a.spa),mac(a.sha)); pairs.add(pr)
                if known_pairs is not None and pr not in known_pairs and pr[0]!='0.0.0.0': c['arp_new_ipmac']+=1
                continue
            if not isinstance(e.data,dpkt.ip.IP): c['nonip']+=1; continue
            p=e.data; si,di=ip(p.src),ip(p.dst); pr=(si,mac(e.src)); pairs.add(pr)
            if known_pairs is not None and pr not in known_pairs: c['ip_new_ipmac']+=1
            s['hosts'].add(si); s['pairs'].add((si,di))
            if not isinstance(p.data,dpkt.tcp.TCP): c['nontcp']+=1; continue
            tc=p.data; c['tcp']+=1
            if tc.flags&dpkt.tcp.TH_SYN and not tc.flags&dpkt.tcp.TH_ACK: c['syn']+=1
            if tc.flags&dpkt.tcp.TH_RST: c['rst']+=1
            if 2404 not in (tc.sport,tc.dport): c['tcp_other']+=1; continue
            d=bytes(tc.data); i=0; s['conns'].add((si,di,tc.sport,tc.dport))
            while i+6<=len(d) and d[i]==0x68:
                L=d[i+1]; cf=d[i+2]
                if cf&1==0:
                    c['i_frame']+=1
                    if i+8<len(d):
                        tid=d[i+6]; cot=d[i+8]&0x3f
                        if tid<45: c['asdu_monitor']+=1
                        elif tid<70: c['asdu_command']+=1; s['cmd_src'].add(si)
                        elif tid>=100: c['asdu_system']+=1
                        c[f'cot{cot}']+=1
                elif cf&3==1: c['s_frame']+=1
                else: c['u_frame']+=1
                i+=2+L
    for t,s in S.items():
        c=C[t]; c['n_hosts']=len(s['hosts']); c['n_pairs']=len(s['pairs']); c['n_conns']=len(s['conns']); c['n_cmd_src']=len(s['cmd_src'])
    d=pd.DataFrame.from_dict(C,orient='index').fillna(0).sort_index(); d=d.reindex(pd.RangeIndex(d.index.min(),d.index.max()+1)).fillna(0); d.index.name='sec'
    return d,pairs
out=[]
V=['n302-pcap-mir2','n303-pcap-mir6','n318-pcap-mir3','n321-pcap-mir2']
ND={}
for v in V:
    _,kp=net(f'{R}/raw/train/pcap/switch-{v}.pcap')
    for rec in ['train','test']:
        d,_=net(f'{R}/raw/{rec}/pcap/switch-{v}.pcap',known_pairs=kp); d.columns=[f'net.{v[:4]}.'+c for c in d.columns]
        ND[rec]=d if rec not in ND else ND[rec].join(d,how='outer')
for rec,sf in [('train','train.n302.state.gz'),('test','test.n302.state.gz')]:
    nd=ND[rec].fillna(0); st=state(f'{R}/{sf}')
    d=st.join(nd,how='left'); nc=[c for c in d.columns if c.startswith('net.')]; d[nc]=d[nc].fillna(0)
    d['recording']=rec; out.append(d.reset_index())
A=pd.concat(out,ignore_index=True); nc=[c for c in A.columns if c.startswith('net.')]; A[nc]=A[nc].fillna(0)
A['label']='normal'; A['event']=''; A['window']='none'
for rec in ['train','test']:
    for e in json.load(open(f'{R}/ipal/{rec}/events.json')):
        m=(A.recording==rec)&(A.sec>=int(e['start']))&(A.sec<=int(e['end']))
        ben='benign' in e['id']; kind=e['description'].split(':')[1]
        A.loc[m,'label']='benign_op' if ben else 'attack'; A.loc[m,'event']=f"{e['id'].split()[0]}:{kind}"
        if not ben:
            m2=(A.recording==rec)&(A.sec>int(e['end']))&(A.sec<=int(e.get('recovery',e['end'])))
            A.loc[m2,'label']='recovery'; A.loc[m2,'event']=f"{e['id'].split()[0]}:{kind}"
A.to_pickle(f'{W}/sher_merged.pkl')
print(A.shape); print(A.groupby(['recording','label']).size()); print('net coverage',(A['net.n302.pkts']>0).groupby(A.recording).mean().to_dict())
t=A[A.recording=='test']
nc=[c for c in A.columns if c.startswith('net.')]
M=t.groupby(t.event.str.split(':').str[1].fillna('normal').replace('', 'normal'))[nc].mean()
sel=[c for c in nc if any(k in c for k in ('asdu_command','arp','new_ipmac','syn','n_cmd_src'))]
print(M[sel].round(2).T.to_string())
