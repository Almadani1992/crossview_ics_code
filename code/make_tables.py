import pandas as pd, numpy as np, ast
from scipy.stats import chi2, binomtest
from statsmodels.stats.proportion import proportion_confint
W='work/'; G='paper/gen/'
R=pd.read_csv(W+'final_eval_v3.csv'); N3=pd.read_csv(W+'final_eval_n302.csv')
OURS='Ours: Network OR Consistency OR Command-response'
NAME={'Network':'Network view','Physical (IF)':'Process view (IF)','Score fusion (sum)':'Score fusion','Consistency':'Cross-device consistency',
      'Command-response (freeze)':'Command--response','Network (command-aware)':'Command-aware network',OURS:'\\textbf{Ours}'}
DS=['Data4Cyber','ProvICS','Sherlock']
MAC={}
def mac(k,v): MAC[k]=v
# ---------- Table: main results
rows=[]
for d in DS:
    r=R[R.dataset==d].set_index('detector')
    dets=['Network','Physical (IF)','Score fusion (sum)','Consistency','Command-response (freeze)']+(['Network (command-aware)'] if d=='Sherlock' else [])+[OURS]
    for i,k in enumerate(dets):
        x=r.loc[k]; dl='--' if np.isnan(x.median_delay_s) else f'{x.median_delay_s:.0f}'
        bo=f'{int(x.benign_ops_alarmed)}/{int(x.n_benign_ops)}' if d=='Sherlock' else '--'
        line=f"{'\\multirow{%d}{*}{%s}'%(len(dets),d) if i==0 else ''} & {NAME[k]} & {int(x.events_detected)}/{int(x.n_events)} & {dl} & {int(x.false_episodes)} ({x.false_episodes_per_day:.1f}) & {100*x.false_alarm_seconds_frac:.2f} & {bo} \\\\"
        if k==OURS: line=line.replace(f"{int(x.events_detected)}/{int(x.n_events)}",f"\\textbf{{{int(x.events_detected)}/{int(x.n_events)}}}")
        rows.append(line)
    rows.append('\\midrule')
rows=rows[:-1]
T=r"""\begin{table*}[t]
\centering
\caption{Detection and false alarms.}
\label{tab:main}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Dataset & Detector & Attacks detected & Median delay (s) & False episodes (per day) & Alarm time (\%) & Operator actions alarmed \\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}}\\[2pt]
\parbox{\textwidth}{\footnotesize False episodes are counted on attack-free time after the warm-up. ProvICS alarm time includes the 3~h after campaign C3, during which the plant remained outside its normal operating envelope; without this period the alarm time of Ours is \MprovalarmxOurs\,\%.}
\end{table*}
"""
open(G+'tab_main.tex','w').write(T)
# ---------- Table: ablation
abl=[('Full method',OURS),('without network check','Ablation: without Network'),('without command--response check','Ablation: without Command-response'),('without consistency check','Ablation: without Consistency')]
rows=[]
for lab,k in abl:
    cells=[]
    for d in DS:
        x=R[(R.dataset==d)&(R.detector==k)].iloc[0]; cells.append(f'{int(x.events_detected)}/{int(x.n_events)} & {int(x.false_episodes)}')
    x=N3[(N3.dataset=='Sherlock')&(N3.detector==k)].iloc[0]; cells.append(f'{int(x.events_detected)}/{int(x.n_events)} & {int(x.false_episodes)}')
    rows.append(f"{lab} & "+' & '.join(cells)+r' \\')
x=R[(R.dataset=='Sherlock')&(R.detector=='Ablation: plain network (not command-aware)')].iloc[0]
y=N3[(N3.dataset=='Sherlock')&(N3.detector=='Ablation: plain network (not command-aware)')].iloc[0]
rows.append(f"network check not command-aware & -- & -- & -- & -- & {int(x.events_detected)}/{int(x.n_events)} & {int(x.false_episodes)} & {int(y.events_detected)}/{int(y.n_events)} & {int(y.false_episodes)} \\\\")
T=r"""\begin{table*}[t]
\centering
\caption{Ablation of the three checks.}
\label{tab:ablation}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{Data4Cyber} & \multicolumn{2}{c}{ProvICS} & \multicolumn{2}{c}{Sherlock} & \multicolumn{2}{c}{Sherlock, control centre only} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Variant & Detected & False ep. & Detected & False ep. & Detected & False ep. & Detected & False ep. \\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
open(G+'tab_ablation.tex','w').write(T)
# ---------- pooled statistics
RR=R[R.dataset.isin(DS)]
det={};
for k in ['Network','Physical (IF)','Score fusion (sum)','Consistency','Command-response (freeze)',OURS]:
    r=RR[RR.detector==k]; s=set()
    for x in r.itertuples(): s|={f'{x.dataset}|{e}' for e in ast.literal_eval(x.detected)}
    det[k]=s
n=46
for k,tag in [(OURS,'ours'),('Score fusion (sum)','fus'),('Network','net'),('Consistency','con'),('Physical (IF)','phy'),('Command-response (freeze)','cr')]:
    kk=len(det[k]); lo,hi=proportion_confint(kk,n,method='wilson'); mac(f'det{tag}',f'{kk}'); mac(f'rate{tag}',f'{100*kk/n:.0f}'); mac(f'lo{tag}',f'{100*lo:.0f}'); mac(f'hi{tag}',f'{100*hi:.0f}')
for k,tag in [('Network','net'),('Score fusion (sum)','fus'),('Consistency','con')]:
    b=len(det[OURS]-det[k]); c=len(det[k]-det[OURS]); p=binomtest(b,b+c,0.5).pvalue
    mac(f'only{tag}',str(b)); mac(f'other{tag}',str(c)); mac(f'p{tag}',f'{p:.3f}')
fo=int(RR[RR.detector==OURS].false_episodes.sum()); ff=int(RR[RR.detector=='Score fusion (sum)'].false_episodes.sum()); fn=int(RR[RR.detector=='Network'].false_episodes.sum())
mac('feours',str(fo)); mac('fefus',str(ff)); mac('fenet',str(fn)); p=binomtest(fo,fo+ff,0.5).pvalue; mac('pfe',f'{p:.0e}'.replace('e-','\\times10^{-')+'}')
mac('cleanh',f"{RR[RR.detector==OURS].clean_hours.sum():.1f}")
# ProvICS post-sabotage alarm share
pv=R[(R.dataset=='ProvICS')&(R.detector=='Consistency')].iloc[0]; pv2=R[(R.dataset=='ProvICS (post-sabotage period excluded)')&(R.detector=='Consistency')].iloc[0]
mac('provalarm',f'{100*pv.false_alarm_seconds_frac:.1f}'); mac('provalarmx',f'{100*pv2.false_alarm_seconds_frac:.1f}')
po=R[(R.dataset=='ProvICS (post-sabotage period excluded)')&(R.detector==OURS)].iloc[0]; mac('provalarmxOurs',f'{100*po.false_alarm_seconds_frac:.1f}')
with open(G+'macros.tex','w') as f:
    for k,v in MAC.items(): f.write(f'\\newcommand{{\\M{k}}}{{{v}}}\n')
print(MAC)
