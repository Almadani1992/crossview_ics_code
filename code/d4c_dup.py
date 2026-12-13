"""Do MITM-forwarded Modbus responses appear twice on the tap (original + modified)?"""
import dpkt, socket, collections, sys
ROOT='raw/d4c/data4cyber_dataset'
def mac(b): return ':'.join('%02x'%x for x in b)
scen=sys.argv[1]
seen={}; stats=collections.Counter(); ex=[]
for ts,buf in dpkt.pcapng.Reader(open(f'{ROOT}/{scen}/network_tap.pcapng','rb')):
    try: e=dpkt.ethernet.Ethernet(buf)
    except Exception: continue
    if not isinstance(e.data,dpkt.ip.IP) or not isinstance(e.data.data,dpkt.tcp.TCP): continue
    p=e.data; t=p.data
    if t.sport!=502 or len(t.data)<9: continue
    pl=bytes(t.data); tid=pl[0:2]; key=(p.src,p.dst,t.sport,t.dport,tid,t.seq)
    stats['rsp']+=1
    if key in seen:
        ots,omac,opl=seen[key]
        if ts-ots<1.0:
            stats['dup']+=1
            if opl!=pl: stats['dup_diff_payload']+=1; 
            if len(ex)<3 and opl!=pl: ex.append((socket.inet_ntoa(p.src),omac,mac(e.src),opl.hex(),pl.hex()))
    seen[key]=(ts,mac(e.src),pl)
print(scen,dict(stats)); [print(x) for x in ex]
