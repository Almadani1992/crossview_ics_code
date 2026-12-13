"""Main evaluation (v3). Deployment protocol: detectors are fit on the clean benign recording; the alarm
threshold of each detector is set on a benign warm-up at the start of each monitored recording
(99.5th percentile). Alarms are merged into episodes (gap <= 30 s). Reported: events detected,
median delay, false-alarm episodes per hour in clean periods."""
import pandas as pd, numpy as np, warnings, json; warnings.filterwarnings('ignore')
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
class MaxZ:
    def __init__(s,k=2): s.k=k
    def fit(s,X): s.mu=np.median(X,0); s.sd=np.maximum(np.median(np.abs(X-s.mu),0)*1.4826,0.1*X.std(0)+1e-3); return s
    def score(s,X): return np.sort(np.abs((X-s.mu)/s.sd),1)[:,-s.k:].mean(1)
class IF:
    def __init__(s,seed=0): s.seed=seed
    def fit(s,X):
        s.mu=np.median(X,0); s.sd=np.median(np.abs(X-s.mu),0)*1.4826+1e-6
        s.m=IsolationForest(n_estimators=200,max_samples=min(4096,len(X)),random_state=s.seed).fit((X-s.mu)/s.sd); return s
    def score(s,X): return -s.m.score_samples((X-s.mu)/s.sd)
class Cons:
    """Cross-variable consistency. Each target variable is predicted by ridge regression (on standardised
    data, closed form via one shared Gram matrix) from all variables that belong to *other* groups
    (other devices/elements); the score is the mean of the k largest standardised residuals."""
    def __init__(s,groups,targets,k=3,alpha=1.0): s.g=np.asarray(groups); s.t=targets; s.k=k; s.a=alpha
    def fit(s,X):
        s.mu=X.mean(0); s.sd=X.std(0)+1e-9; Z=(X-s.mu)/s.sd; G=Z.T@Z; s.W=[]
        for j in s.t:
            if X[:,j].std()<1e-9: continue
            o=np.where(s.g!=s.g[j])[0]
            w=np.linalg.solve(G[np.ix_(o,o)]+s.a*np.eye(len(o)),G[o,j]); e=np.std(Z[:,j]-Z[:,o]@w)+1e-9
            s.W.append((j,o,w,e))
        return s
    def residuals(s,X):
        Z=(X-s.mu)/s.sd; return np.array([np.abs(Z[:,j]-Z[:,o]@w)/e for j,o,w,e in s.W]).T
    def score(s,X): return np.sort(s.residuals(X),1)[:,-s.k:].mean(1)
class ConsSk:
    def __init__(s,groups,targets,k=3): s.g=np.asarray(groups); s.t=targets; s.k=k
    def fit(s,X):
        s.M=[]
        for j in s.t:
            if X[:,j].std()<1e-9: continue
            o=np.where(s.g!=s.g[j])[0]; mu,sd=X[:,o].mean(0),X[:,o].std(0)+1e-9
            m=Ridge(alpha=1.0).fit((X[:,o]-mu)/sd,X[:,j]); e=np.std(X[:,j]-m.predict((X[:,o]-mu)/sd))+1e-9
            s.M.append((j,o,mu,sd,m,e))
        return s
    def residuals(s,X): return np.array([np.abs(X[:,j]-m.predict((X[:,o]-mu)/sd))/e for j,o,mu,sd,m,e in s.M]).T
    def score(s,X): return np.sort(s.residuals(X),1)[:,-s.k:].mean(1)
def episodes(a,gap=30):
    """list of (start,end) of alarm episodes, merging alarms separated by <= gap seconds"""
    idx=np.where(a)[0]
    if len(idx)==0: return []
    eps=[[idx[0],idx[0]]]
    for i in idx[1:]:
        if i-eps[-1][1]<=gap: eps[-1][1]=i
        else: eps.append([i,i])
    return eps
def run_block(views,dets,fit_i,blocks):
    """blocks: list of (index array, warm-up positions). returns dict det -> concatenated scaled scores"""
    out={}
    for dn,(v,fac) in dets.items():
        m=fac().fit(views[v][fit_i]); parts=[]
        for idx,wu in blocks:
            s=m.score(views[v][idx]); c=s[wu]; parts.append((s-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9))
        out[dn]=np.concatenate(parts)
    parts=[];o=0
    for idx,wu in blocks:
        s=out['Network'][o:o+len(idx)]+out['Physical'][o:o+len(idx)]; c=s[wu]
        parts.append((s-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9)); o+=len(idx)
    out['Score fusion']=np.concatenate(parts)
    out['Ours: Network OR Consistency']=np.maximum(out['Network'],out['Consistency'])
    return out
def metrics(S,events,clean,excl):
    """events: list of (name, idx). clean: bool mask of clean benign seconds (warm-up removed).
    excl: bool mask of seconds that are neither clean nor attack (e.g. disturbed post-attack periods)"""
    rows=[]
    for dn,s in S.items():
        a=s>1.0; eps=episodes(a)
        attack=np.zeros(len(a),bool)
        for _,i in events: attack[i]=True
        fa=[e for e in eps if clean[e[0]:e[1]+1].any() and not attack[e[0]:e[1]+1].any() and not excl[e[0]:e[1]+1].any()]
        det=[];dl=[]
        for _,i in events:
            hit=np.where(a[i])[0]; det.append(len(hit)>0)
            if len(hit): dl.append(hit[0])
        rows.append(dict(detector=dn,detected=sum(det),n_events=len(det),median_delay_s=float(np.median(dl)) if dl else np.nan,
                         fa_episodes_per_h=len(fa)/(clean.sum()/3600),fa_seconds_frac=a[clean].mean(),**{n:int(d) for (n,_),d in zip(events,det)}))
    return pd.DataFrame(rows)
def persist(s,k,w=10):
    """alarm only where at least k of the last w seconds were above threshold (score kept >1 there)"""
    a=(s>1.0).astype(int); r=pd.Series(a).rolling(w,min_periods=1).sum().values
    return np.where(r>=k,np.maximum(s,1.0001),np.minimum(s,0.9999))
def add_ours(S,k):
    S[f'Network (persist {k}/10)']=persist(S['Network'],k)
    S[f'Ours: persistent Network OR Consistency (k={k})']=np.maximum(S[f'Network (persist {k}/10)'],S['Consistency'])
    return S

def run_block_cached(views,dets,fit_i,blocks,cache):
    out={}
    for dn,(v,fac) in dets.items():
        m=fac().fit(views[v][fit_i]); parts=[]
        for idx,wu in blocks:
            sc=m.score(views[v][idx]); c=sc[wu]; parts.append((sc-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9))
        out[dn]=np.concatenate(parts)
    for dn in ('Network','Consistency'):
        if dn in out: cache[dn]=out[dn]
        else: out[dn]=cache[dn]
    parts=[];o=0
    for idx,wu in blocks:
        sc=out['Network'][o:o+len(idx)]+out['Physical'][o:o+len(idx)]; c=sc[wu]
        parts.append((sc-np.median(c))/(np.percentile(c,99.5)-np.median(c)+1e-9)); o+=len(idx)
    out['Score fusion']=np.concatenate(parts)
    out['Ours: Network OR Consistency']=np.maximum(out['Network'],out['Consistency'])
    return out
