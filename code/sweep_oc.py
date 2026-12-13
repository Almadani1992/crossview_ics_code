"""operating characteristic: detections vs false episodes for all detectors at a common alarm percentile"""
import sys, pandas as pd, time
sys.path.insert(0,'code'); import final_lib as F
rows=[]
for q in [99.0,99.5,99.8,99.9,99.95,99.99]:
    t=time.time(); R,_=F.evaluate(q_ours=q,q_one=q); R['q']=q; rows.append(R); print(q,round(time.time()-t),flush=True)
    pd.concat(rows).to_csv('work/sweep_oc.csv',index=False)
