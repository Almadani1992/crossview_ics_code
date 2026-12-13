"""Per-second network features from Data4Cyber network_tap.pcapng."""
import dpkt, socket, sys, os, numpy as np, pandas as pd, collections, json
ROOT='raw/d4c/data4cyber_dataset'
def mac(b): return ':'.join('%02x'%x for x in b)
def ip(b):
    try: return socket.inet_ntoa(b)
    except Exception: return ''
def parse(scen):
    m=pd.read_csv(f'{ROOT}/{scen}/ip_device_mapping.csv')
    known_ip=set(m.ip.dropna()); ipmac={r.ip:r.mac_addresses for r in m.itertuples() if isinstance(r.mac_addresses,str)}
    rows=collections.defaultdict(lambda: collections.Counter())
    sets=collections.defaultdict(lambda: collections.defaultdict(set))
    arp_seen={}; rsp_seen={}
    f=open(f'{ROOT}/{scen}/network_tap.pcapng','rb')
    rd=dpkt.pcapng.Reader(f)
    for ts,buf in rd:
        sec=int(ts); c=rows[sec]
        c['pkts']+=1; c['bytes']+=len(buf)
        try: eth=dpkt.ethernet.Ethernet(buf)
        except Exception: c['bad']+=1; continue
        sm=mac(eth.src)
        if isinstance(eth.data,dpkt.arp.ARP):
            a=eth.data; c['arp']+=1
            if a.op==2: c['arp_reply']+=1
            spa=ip(a.spa); sha=mac(a.sha)
            if spa in ipmac and ipmac[spa].lower()!=sha: c['arp_ipmac_conflict']+=1
            if spa in arp_seen and arp_seen[spa]!=sha: c['arp_mac_change']+=1
            arp_seen[spa]=sha
            continue
        if not isinstance(eth.data,dpkt.ip.IP): c['nonip']+=1; continue
        p=eth.data; s=ip(p.src); d=ip(p.dst)
        if s not in known_ip or d not in known_ip: c['unknown_host']+=1
        if s in ipmac and ipmac[s].lower()!=sm: c['ip_mac_mismatch']+=1
        S=sets[sec]; S['pairs'].add((s,d)); S['srcs'].add(s)
        if isinstance(p.data,dpkt.icmp.ICMP): c['icmp']+=1; S['icmp_dst'].add(d); continue
        if isinstance(p.data,dpkt.udp.UDP): c['udp']+=1; continue
        if not isinstance(p.data,dpkt.tcp.TCP): c['other_ip']+=1; continue
        t=p.data; c['tcp']+=1
        if t.dport<1024 or t.dport in (1883,8080,1880): S['dports'].add((s,t.dport))
        if t.flags & dpkt.tcp.TH_SYN and not t.flags & dpkt.tcp.TH_ACK: S['syn_dst'].add((s,d,t.dport))
        if t.flags & dpkt.tcp.TH_SYN and not t.flags & dpkt.tcp.TH_ACK: c['syn']+=1
        if t.flags & dpkt.tcp.TH_RST: c['rst']+=1
        port=min(t.sport,t.dport)
        if 502 in (t.sport,t.dport):
            c['modbus']+=1
            pl=bytes(t.data)
            if len(pl)>=8:
                fc=pl[7]
                req = t.dport==502
                if fc & 0x80: c['mb_exception']+=1
                else: c[f'mb_{"req" if req else "rsp"}_fc{fc}']+=1
                if req and fc in (5,6,15,16): c['mb_write']+=1
                if req and s not in ('192.168.1.11',): c['mb_req_nondms']+=1
                if not req and len(pl)>=9:
                    key=(p.src,p.dst,t.dport,pl[0:2],t.seq)
                    if key in rsp_seen and ts-rsp_seen[key][0]<1.0:
                        c['mb_dup_rsp']+=1
                        if rsp_seen[key][1]!=pl: c['mb_dup_rsp_valdiff']+=1
                    rsp_seen[key]=(ts,pl)
        elif 1883 in (t.sport,t.dport): c['mqtt']+=1; c['mqtt_bytes']+=len(t.data)
        elif port in (22,80,443): c['tcp_mgmt']+=1
        else: c['tcp_other_port']+=1
    for sec,S in sets.items():
        c=rows[sec]; c['n_pairs']=len(S['pairs']); c['n_srcs']=len(S['srcs']); c['n_icmp_dst']=len(S['icmp_dst'])
        c['n_dports']=len(S['dports']); c['n_syn_targets']=len(S['syn_dst'])
    df=pd.DataFrame.from_dict(rows,orient='index').fillna(0).sort_index()
    df.index.name='sec'
    return df
if __name__=='__main__':
    for scen in sorted(os.listdir(ROOT)):
        if not scen.startswith('S'): continue
        df=parse(scen); df.to_csv(f'work/d4c_net_{scen}.csv')
        print(scen, df.shape, df.sum().astype(int).to_dict())
