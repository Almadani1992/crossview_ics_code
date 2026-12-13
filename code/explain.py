"""Command-response consistency: process changes must be explained by legitimate commands.
(1) unexplained jumps: many measurements change abruptly with no legitimate command nearby;
(2) unexplained freezes: a measurement stops updating for longer than ever seen in training, while it was live,
    unless a legitimate command changed the configuration (e.g. a line taken out of service)."""
import numpy as np
class CommandResponse:
    def __init__(s,lead=20,lag=5,q=99.9,min_vars=3,freeze_factor=2.0): s.lead=lead; s.lag=lag; s.q=q; s.m=min_vars; s.ff=freeze_factor
    def fit(s,X,cmd):
        D=np.abs(np.diff(X,axis=0)); near=s._near(cmd,len(X))[1:]
        s.jthr=np.percentile(D[~near],s.q,axis=0)+1e-9*np.maximum(1,np.abs(X).mean(0))
        cnt=(D>s.jthr).sum(1); s.cthr=max(s.m,np.percentile(cnt[~near],s.q))
        s.maxrun=np.array([s._maxrun(X[:,j]) for j in range(X.shape[1])]); s.live=X.std(0)>0
        return s
    def _near(s,cmd,n):
        nr=np.zeros(n,bool)
        for t in np.where(cmd)[0]: nr[max(0,t-s.lag):t+s.lead+1]=True
        return nr
    @staticmethod
    def _maxrun(x):
        same=np.r_[False,np.diff(x)==0]; best=cur=0
        for v in same: cur=cur+1 if v else 0; best=max(best,cur)
        return best
    def score(s,X,cmd):
        n=len(X); near=s._near(cmd,n)
        D=np.r_[np.zeros((1,X.shape[1])),np.abs(np.diff(X,axis=0))]
        jump=((D>s.jthr).sum(1)>s.cthr)&~near
        # freeze: run length of unchanged values, reset after commanded changes
        run=np.zeros(X.shape[1]); frz=np.zeros(n,bool); excused=np.zeros(X.shape[1],bool); last_cmd=-10**9
        for t in range(1,n):
            if near[t]: excused[:]=False; last_cmd=t
            same=D[t]==0; run=np.where(same,run+1,0)
            if t-last_cmd<s.lead+5: excused|=same          # variables that go flat right after a command are explained
            excused&=same
            lim=np.maximum(s.maxrun*s.ff,30)
            frz[t]=np.any((run>lim)&s.live&~excused)
        return jump,frz
