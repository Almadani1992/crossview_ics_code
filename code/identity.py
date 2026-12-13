"""Discover (near-)exact linear identities among reported process variables (conservation laws, equal-voltage
incidence) with orthogonal matching pursuit, and score violations."""
import numpy as np
from sklearn.linear_model import OrthogonalMatchingPursuit
class Identities:
    def __init__(s,groups,targets,max_terms=10,rel_tol=1e-3):
        s.g=np.asarray(groups); s.t=list(targets); s.K=max_terms; s.tol=rel_tol
    def fit(s,X):
        sd=X.std(0); mag=np.maximum(1.0,np.abs(X.mean(0))); ok=sd>1e-4*mag; s.L=[]
        for j in s.t:
            if not ok[j]: continue
            o=np.where((s.g!=s.g[j])&ok)[0]; mu,sg=X[:,o].mean(0),X[:,o].std(0)
            Z=(X[:,o]-mu)/sg; y=X[:,j]-X[:,j].mean()
            m=OrthogonalMatchingPursuit(tol=(s.tol*sd[j])**2*len(X)).fit(Z,y)
            nz=np.flatnonzero(m.coef_)
            if len(nz)==0 or len(nz)>s.K: continue
            r=y-m.predict(Z)
            if r.std()<=s.tol*sd[j]:
                s.L.append((j,o[nz],m.coef_[nz]/sg[nz],X[:,j].mean()-np.dot(m.coef_[nz],mu[nz]/sg[nz]),sd[j]))
        return s
    def residuals(s,X):
        """violation of each identity in units of the target's training standard deviation"""
        return np.array([np.abs(X[:,j]-(X[:,o]@c+b))/sd for j,o,c,b,sd in s.L]).T
    def describe(s,names,n=10):
        out=[]
        for j,o,c,b,sd in s.L[:n]:
            out.append(names[j]+' = '+' + '.join(f'{v:.3g}*{names[i]}' for i,v in zip(o,c)))
        return out

def layout_identities(X,groups,targets,disc_idx,legit_cmd,init_fit,W=300,settle=30,burst=60,rel_tol=1e-2,k=1):
    """Exact-identity consistency with re-discovery after every commanded configuration change.
    init_fit: rows used for the initial identity set. Returns score, blind mask, uncommanded flag, segments."""
    n=len(X); score=np.zeros(n); blind=np.zeros(n,bool); unc=np.zeros(n,bool); segs=[]
    dch=np.r_[False,np.any(np.diff(X[:,disc_idx],axis=0)!=0,axis=1)]
    near=np.zeros(n,bool)
    for t in np.where(legit_cmd)[0]: near[max(0,t-2):t+21]=True
    bounds=[0]; last=-10**9
    for t in np.where(dch)[0]:
        if t-last>burst: bounds.append(t)
        last=t
    bounds.append(n); I=Identities(groups,targets,rel_tol=rel_tol).fit(init_fit)
    for a,b in zip(bounds[:-1],bounds[1:]):
        if a==0: start=0
        else:
            if not near[a]: unc[a:min(n,a+W)]=True
            lo,hi=a+settle,min(b,a+settle+W)
            if hi-lo>=60: I=Identities(groups,targets,rel_tol=rel_tol).fit(X[lo:hi]); start=hi
            else: start=b
            blind[a:start]=True
        if start<b and len(I.L):
            R=I.residuals(X[start:b])/rel_tol; score[start:b]=np.sort(R,1)[:,-k:].mean(1)
        segs.append((a,b,len(I.L)))
    return score,blind,unc,segs
