"""Per-second network features from Sherlock mirror-port pcaps (IEC 60870-5-104)."""
import dpkt, socket, collections, sys, glob, os, pandas as pd
def ip(b): return socket.inet_ntoa(b)
def mac(b): return ':'.join('%02x'%x for x in b)
def parse(files, known_hosts=None):
    C=collections.defaultdict(collections.Counter); S=collections.defaultdict(lambda: collections.defaultdict(set))
    arp={}; hosts=set()
    for f in files:
        tag=os.path.basename(f).split('-')[1]          # mirror switch id
        for ts,buf in dpkt.pcap.Reader(open(f,'rb')):
            t=int(ts); c=C[t]; s=S[t]
            c[f'{tag}.pkts']+=1
            try: e=dpkt.ethernet.Ethernet(buf)
            except Exception: continue
            if isinstance(e.data,dpkt.arp.ARP):
                a=e.data; c['arp']+=1; spa=ip(a.spa); sha=mac(a.sha)
                if spa in arp and arp[spa]!=sha: c['arp_mac_change']+=1
                arp[spa]=sha; continue
            if not isinstance(e.data,dpkt.ip.IP): continue
            p=e.data; sa,da=ip(p.src),ip(p.dst); hosts.update((sa,da))
            if known_hosts is not None and (sa not in known_hosts or da not in known_hosts): c['unknown_host']+=1
            s['pairs'].add((sa,da))
            if not isinstance(p.data,dpkt.tcp.TCP): c['non_tcp']+=1; continue
            tc=p.data
            if tc.flags&dpkt.tcp.TH_SYN and not tc.flags&dpkt.tcp.TH_ACK: c['syn']+=1
            if tc.flags&dpkt.tcp.TH_RST: c['rst']+=1
            if 2404 not in (tc.sport,tc.dport): c['tcp_other']+=1; continue
            pl=bytes(tc.data); k=0
            while k+6<=len(pl) and pl[k]==0x68:          # several APDUs may share one segment
                L=pl[k+1]; cf=pl[k+2]
                if cf&1==0:
                    c['apdu_I']+=1
                    if k+12<=len(pl):
                        typ=pl[k+6]; cot=pl[k+8]&0x3f; c[f'type{typ}']+=1; c[f'cot{cot}']+=1
                        if 45<=typ<=69: c['cmd']+=1; s['cmd_src'].add(sa)
                elif cf&3==1: c['apdu_S']+=1
                else: c['apdu_U']+=1
                k+=L+2
    for t,s in S.items(): C[t]['n_pairs']=len(s['pairs']); C[t]['n_cmd_src']=len(s['cmd_src'])
    df=pd.DataFrame.from_dict(C,orient='index').fillna(0).sort_index(); df.index.name='sec'
    return df,hosts
R='raw/sherlock/01-Basic/raw'
tr,hosts=parse(sorted(glob.glob(f'{R}/train/pcap/*.pcap')))
te,_=parse(sorted(glob.glob(f'{R}/test/pcap/*.pcap')),hosts)
tr2,_=parse(sorted(glob.glob(f'{R}/train/pcap/*.pcap')),hosts)
tr2.to_csv('work/sher_net_train.csv'); te.to_csv('work/sher_net_test.csv')
print(tr2.shape,te.shape); print(te.sum().sort_values(ascending=False).head(30).astype(int).to_dict())
