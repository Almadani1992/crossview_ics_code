"""Per-second IEC-104 command sources at every vantage point; legitimate controllers = hosts that issue
commands in the training recording."""
import dpkt, socket, collections, pandas as pd, numpy as np
R='raw/sherlock/01-Basic'
V=['n302-pcap-mir2','n303-pcap-mir6','n318-pcap-mir3','n321-pcap-mir2']
def ip(b): return socket.inet_ntoa(b)
def cmds(f):
    out=[]
    with open(f,'rb') as fh:
        for ts,buf in dpkt.pcap.Reader(fh):
            try: e=dpkt.ethernet.Ethernet(buf); p=e.data; t=p.data
            except Exception: continue
            if not isinstance(p,dpkt.ip.IP) or not isinstance(t,dpkt.tcp.TCP) or 2404 not in (t.sport,t.dport): continue
            d=bytes(t.data); i=0
            while i+8<len(d) and d[i]==0x68:
                L=d[i+1]
                if d[i+2]&1==0:
                    tid=d[i+6]; cot=d[i+8]&0x3f
                    if 45<=tid<70 and cot==6: out.append((int(ts),ip(p.src),ip(p.dst),tid))   # activation requests
                i+=2+L
    return pd.DataFrame(out,columns=['sec','src','dst','tid'])
C={}
for rec in ['train','test']:
    C[rec]=pd.concat([cmds(f'{R}/raw/{rec}/pcap/switch-{v}.pcap').assign(vp=v[:4]) for v in V])
legit=set(C['train'].src); print('command sources in training:',legit)
t=C['test']; print('command sources in test:',t.groupby('src').size().to_dict())
t['legit']=t.src.isin(legit); t.to_csv('work/sher_cmds_test.csv',index=False); C['train'].to_csv('work/sher_cmds_train.csv',index=False)
