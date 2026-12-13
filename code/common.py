"""Shared detectors and event-level metrics for the cross-view consistency study."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge

class MaxZ:
    """per-feature robust z-score; score = mean of the k largest |z| (network view)"""
    def __init__(s,k=2): s.k=k
    def fit(s,X):
        s.mu=np.median(X,0); s.sd=np.maximum(np.median(np.abs(X-s.mu),0)*1.4826,0.1*X.std(0)+1e-3); return s
    def score(s,X): return np.sort(np.abs((X-s.mu)/s.sd),1)[:,-s.k:].mean(1)

class IF:
    """Isolation Forest on robust-scaled features (single-view anomaly baseline)"""
    def __init__(s,seed=0): s.seed=seed
    def fit(s,X):
        s.mu=np.median(X,0); s.sd=np.median(np.abs(X-s.mu),0)*1.4826+1e-6
        s.m=IsolationForest(n_estimators=200,max_samples=min(4096,len(X)),random_state=s.seed).fit((X-s.mu)/s.sd); return s
    def score(s,X): return -s.m.score_samples((X-s.mu)/s.sd)

class Consistency:
    """Cross-device consistency: every target variable is predicted only from variables of OTHER
    devices/elements (groups); score = mean of the k largest standardized absolute residuals."""
    def __init__(s,groups,targets,k=3,alpha=1.0,floor=0.1,sparse=None): s.g=np.asarray(groups); s.t=list(targets); s.k=k; s.a=alpha; s.floor=floor; s.sparse=sparse
    def fit(s,X):
        s.M=[]
        sd_all=X.std(0); mag=np.maximum(1.0,np.abs(X.mean(0)))
        ok=sd_all>1e-4*mag                      # ignore variables that are (near-)constant in training
        for j in s.t:
            if not ok[j]: continue
            o=np.where((s.g!=s.g[j])&ok)[0]
            mu,sd=X[:,o].mean(0),X[:,o].std(0)
            if s.sparse:     # sparse relation (few other variables): recovers local conservation laws
                from sklearn.linear_model import OrthogonalMatchingPursuit
                m=OrthogonalMatchingPursuit(n_nonzero_coefs=s.sparse).fit((X[:,o]-mu)/sd,X[:,j])
            else:
                m=Ridge(alpha=s.a).fit((X[:,o]-mu)/sd,X[:,j])
            e=max(np.std(X[:,j]-m.predict((X[:,o]-mu)/sd)),s.floor*sd_all[j])
            s.M.append((j,o,mu,sd,m,e))
        return s
    def residuals(s,X,signed=False):
        R=np.array([(X[:,j]-m.predict((X[:,o]-mu)/sd))/e for j,o,mu,sd,m,e in s.M]).T
        return R if signed else np.abs(R)
    def score(s,X): return np.sort(s.residuals(X),1)[:,-s.k:].mean(1)

def scale(cal,x,q=99.5):
    lo,hi=np.median(cal),np.percentile(cal,q); return (x-lo)/(hi-lo+1e-12)

def episodes(alarm,gap=30):
    """merge alarm seconds into episodes (start,end) when separated by <= gap seconds"""
    idx=np.where(alarm)[0]
    if len(idx)==0: return []
    ep=[];s=idx[0];p=idx[0]
    for i in idx[1:]:
        if i-p>gap: ep.append((s,p)); s=i
        p=i
    ep.append((s,p)); return ep

def event_metrics(alarm,events,exclude,benign_events=(),hours=None):
    """events: list of (name,start_idx,end_idx) attack windows (end includes recovery);
    exclude: bool mask of seconds that are not 'clean benign' (attack/recovery/unclear);
    benign_events: list of (name,start,end) benign operator actions."""
    det={};delay={}
    for n,a,b in events:
        h=np.where(alarm[a:b+1])[0]; det[n]=len(h)>0; delay[n]=h[0] if len(h) else np.nan
    eps=episodes(alarm)
    false_eps=[e for e in eps if not exclude[e[0]:e[1]+1].any()]
    clean_h=(~exclude).sum()/3600 if hours is None else hours
    ben_hit={n:bool(alarm[a:b+61].any()) for n,a,b in benign_events}
    return dict(events_detected=sum(det.values()),n_events=len(events),
                median_delay_s=float(np.nanmedian(list(delay.values()))) if any(det.values()) else np.nan,
                false_episodes=len(false_eps), clean_hours=clean_h, false_episodes_per_day=len(false_eps)/clean_h*24, false_alarm_seconds_frac=float(alarm[~exclude].mean()),
                benign_ops_alarmed=sum(ben_hit.values()), n_benign_ops=len(benign_events)), det

def anchored_consistency(Rres,disc,cmd,init_idx,k=3,lead=15,lag=2,settle=5,win=60):
    """Command-aware re-anchoring.
    Rres : (n,targets) standardized signed residuals of the Consistency model (positive scale)
    disc : bool (n,) seconds with a discrete process change (switch/connection/setpoint)
    cmd  : bool (n,) seconds with a command from the legitimate controller (network view)
    init_idx: indices used for the initial anchor (benign warm-up)
    A discrete change preceded by a legitimate command (within `lead` s, or `lag` s after) is 'commanded':
    the anchor is re-estimated on [t+settle, t+settle+win] and the consistency score is masked meanwhile.
    A discrete change with no legitimate command is 'uncommanded' and raises the command-response flag."""
    n=len(Rres); anchor=np.median(Rres[init_idx],0); A=np.tile(anchor,(n,1)); mask=np.zeros(n,bool); unc=np.zeros(n,bool)
    cmd_near=np.zeros(n,bool)
    ci=np.where(cmd)[0]
    for t in ci: cmd_near[max(0,t-lag):t+lead+1]=True
    t=0; cur=anchor
    events=np.where(disc)[0]
    last=-10**9
    for t in events:
        if t-last<win: continue            # treat bursts of changes as one change
        last=t
        if cmd_near[t]:
            a,b=t+settle,min(n,t+settle+win)
            if b-a>10: cur=np.median(Rres[a:b],0)
            A[t:]=cur; mask[t:b]=True
        else:
            unc[t:min(n,t+win)]=True
    D=np.abs(Rres-A)
    s=np.sort(D,1)[:,-k:].mean(1)
    return s,mask,unc

def adaptive_consistency(Rs,init_idx,half_life=1800,k=3,thr=None,freeze=True):
    """Signed residuals Rs (n,m). Baseline = exponentially weighted mean of past residuals (slow operating-point
    drift, e.g. daily load cycles); the baseline is frozen while the detector is in alarm so an attack is not absorbed.
    Score = mean of the k largest |R_t - baseline_{t-1}|. thr: alarm threshold on the raw score (if None: no freezing)."""
    a=1-0.5**(1/half_life); b=np.median(Rs[init_idx],0).astype(float); n=len(Rs); s=np.zeros(n)
    for t in range(n):
        d=np.abs(Rs[t]-b); s[t]=np.sort(d)[-k:].mean()
        if not (freeze and thr is not None and s[t]>thr): b=b+a*(Rs[t]-b)
    return s

class LayoutAwareConsistency:
    """Consistency model that is re-learned for every process configuration (layout).
    Configurations are keyed by the vector of discrete states (switch positions, connections, setpoints).
    A configuration seen before (training or earlier in the monitored recording) re-uses its model; a new
    configuration that follows a legitimate command is learned from the first `W` seconds after the change
    (consistency is muted meanwhile: 'blind' time). Discrete changes with no legitimate command are flagged."""
    def __init__(s,groups,targets,disc_cols_idx,k=3,alpha=10.0,W=600,settle=30,burst=60,floor=0.1):
        s.g=groups; s.t=targets; s.d=disc_cols_idx; s.k=k; s.a=alpha; s.W=W; s.settle=settle; s.burst=burst; s.floor=floor
    def _fit(s,X):
        n=len(X); a=X[:int(n*2/3)]; b=X[int(n*2/3):]
        m=Consistency(s.g,s.t,k=s.k,alpha=s.a,floor=s.floor).fit(a)
        # residual scale from held-out third of the window, never smaller than the in-sample scale
        R=m.residuals(b); scale=np.maximum(np.percentile(R,99.5,axis=0),1.0)
        return (m,scale)
    def fit_library(s,X_train):
        key=lambda r: tuple(np.round(r[s.d],3))
        keys=np.array([hash(key(r)) for r in X_train]); s.lib={}
        for kv in np.unique(keys):
            idx=np.where(keys==kv)[0]
            if len(idx)>=900: s.lib[kv]=s._fit(X_train[idx[::2]])
        return s
    def run(s,X,legit_cmd):
        n=len(X); key=lambda r: hash(tuple(np.round(r[s.d],3)))
        score=np.zeros(n); blind=np.zeros(n,bool); unc=np.zeros(n,bool); used=[]
        dch=np.r_[False,np.any(np.diff(X[:,s.d],axis=0)!=0,axis=1)]
        near=np.zeros(n,bool)
        for t in np.where(legit_cmd)[0]: near[max(0,t-2):t+21]=True
        bounds=[0]; last=-10**9
        for t in np.where(dch)[0]:
            if t-last>s.burst: bounds.append(t)
            last=t
        bounds.append(n)
        cur=None
        for a,b in zip(bounds[:-1],bounds[1:]):
            # wait until the burst of changes settles, then identify the configuration
            c0=min(b-1,a+s.settle) if a>0 else a
            kv=key(X[min(b-1,a+s.burst if a>0 else a)])
            if a>0 and not near[a]: unc[a:min(n,a+s.W)]=True
            if kv in s.lib: cur=s.lib[kv]; start=a+(s.settle if a>0 else 0); src='library'
            elif b-a>s.settle+s.W*0.5:
                lo,hi=a+s.settle,min(b,a+s.settle+s.W); cur=s._fit(X[lo:hi]); s.lib[kv]=cur; start=hi; src='learned'
            else: start=b; src='too short'
            blind[a:start]=True
            if cur is not None and start<b:
                m,sc=cur; R=m.residuals(X[start:b])/sc
                score[start:b]=np.sort(R,1)[:,-s.k:].mean(1)
            used.append((a,b,src))
        s.segments=used
        return score,blind,unc
