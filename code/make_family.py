"""detection by attack family (Table) from final_eval_v3"""
import pandas as pd, ast
R=pd.read_csv('work/final_eval_v3.csv'); E=pd.read_pickle('work/event_lists.pkl')
FAM={'Reconnaissance':['C1:recon_scan','C2:slow_enum','C4:full_recon'],
 'Unauthorized command':['S1:industroyer_active_solar_power','S2:industroyer_active_battery_storage','C1:register_inject','C2:setpoint_drift','C2:override_disable','C4:return_escalate']+[e for e in E['Sherlock'] if 'industroyer' in e],
 'MITM / false data':['S4:mitm_phase_1','S4:mitm_phase_2','S5:mitm_phase_1','S5:mitm_phase_2','C2:arp_mitm','C3:sensor_spoof','C4:arp_mitm','C4:false_data']+[e for e in E['Sherlock'] if 'arp' in e],
 'Measurement drift / freeze':[e for e in E['Sherlock'] if 'drift' in e or 'freeze' in e],
 'Denial of service':['C1:dos_flood'],
 'Impact, dwell and clean-up':['C1:restore','C2:stealth_restore','C3:damage_observe','C3:evidence_cleanup','C4:dwell','C4:full_cleanup'],
 'Host-level access':['C3:initial_access','C3:ladder_upload'],
 'External signal (MQTT)':['S6:attack_mqtt','S6:mqtt_price_manipulation']}
allev=sum(E.values(),[]); assert sorted(sum(FAM.values(),[]))==sorted(allev), set(allev)^set(sum(FAM.values(),[]))
DET={'Network':'Network','Process (IF)':'Physical (IF)','Score fusion':'Score fusion (sum)','Consistency':'Consistency','Command--response':'Command-response (freeze)','Ours':'Ours: Network OR Consistency OR Command-response'}
R=R[R.dataset.isin(['Data4Cyber','ProvICS','Sherlock'])]
det={k:set(sum([ast.literal_eval(x) for x in R[R.detector==v].detected],[])) for k,v in DET.items()}
rows=[]
for f,evs in FAM.items():
    rows.append([f,len(evs)]+[sum(e in det[k] for e in evs) for k in DET])
T=pd.DataFrame(rows,columns=['Family','n']+list(DET)); print(T.to_string(index=False)); print(T.sum(numeric_only=True))
L=[r'\begin{table}[t]',r'\centering',r'\caption{Attacks detected per attack family.}',r'\label{tab:family}',r'\footnotesize',r'\setlength{\tabcolsep}{2.2pt}',
   r'\begin{tabular}{lccccccc}',r'\toprule',r'Family & $n$ & Net. & Proc. & Fus. & Cons. & C--R & Ours \\',r'\midrule']
for r in rows:
    best=max(r[2:]); L.append(' & '.join([r[0],str(r[1])]+[(r'\textbf{%d}'%v if v==best and v>0 else str(v)) for v in r[2:]])+r' \\')
tot=T.sum(numeric_only=True); L+= [r'\midrule',' & '.join(['Total',str(tot.n)]+[(r'\textbf{%d}'%tot[k] if k=='Ours' else str(tot[k])) for k in DET])+r' \\',r'\bottomrule',r'\end{tabular}',r'\end{table}']
open('paper/gen/tab_family.tex','w').write('\n'.join(L)+'\n')
