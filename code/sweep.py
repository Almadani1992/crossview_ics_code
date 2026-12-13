import sys, pandas as pd, final_lib as F, os
kind=sys.argv[1]; vals=[float(v) for v in sys.argv[2:]]
out=f'work/sweep_{kind}.csv'
for v in vals:
    kw={'shift':dict(shift=int(v)),'warmup':dict(wu_mult=v),'q':dict(q_ours=v,q_one=v)}[kind]
    R,_=F.evaluate(**kw); R[kind]=v
    R.drop(columns=['detected']).to_csv(out,mode='a',header=not os.path.exists(out),index=False); print(kind,v,'done',flush=True)
